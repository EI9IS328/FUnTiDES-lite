//************************************************************************
//   proxy application v.0.0.1
//
//  semproxy.cpp: the main interface of  proxy application
//
//************************************************************************

#include "sem_proxy.h"
#include <rle.h>
#include "pressure_statistics.h"
#include "ppm_writer.h"

#include <cartesian_struct_builder.h>
#include <cartesian_unstruct_builder.h>
#include <sem_solver_acoustic.h>
#include <source_and_receiver_utils.h>

#include <cxxopts.hpp>
#include <iostream>
#include <sstream>
#include <variant>
#include <cmath>
#include <cstdint>
#include <limits>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <cerrno>
#include <fcntl.h>
#include <system_error>
#include <unistd.h>

using namespace SourceAndReceiverUtils;

// std::ofstream has already flushed and closed the file. Open it again
// without truncating it and time the full persistence request.
static void syncOutputFile(const std::filesystem::path& path, std::optional<double>& seconds,
                           bool phaseTimers = true)
{
  using Clock = std::chrono::steady_clock;
  const auto start = phaseTimers ? Clock::now() : Clock::time_point{};
  const int fd = ::open(path.c_str(), O_WRONLY | O_CLOEXEC);
  if (fd == -1)
    throw std::system_error(errno, std::generic_category(), "Cannot open for fsync: " + path.string());

  int result;
  do
  {
    result = ::fsync(fd);
  } while (result == -1 && errno == EINTR);
  const int syncError = result == -1 ? errno : 0;
  const int closeResult = ::close(fd);
  const int closeError = closeResult == -1 ? errno : 0;
  if (syncError)
    throw std::system_error(syncError, std::generic_category(), "Cannot fsync " + path.string());
  if (closeError)
    throw std::system_error(closeError, std::generic_category(), "Cannot close " + path.string());
  if (phaseTimers)
    seconds = seconds.value_or(0) + std::chrono::duration<double>(Clock::now() - start).count();
}

static std::vector<double> readHistogramEdges(const std::string& path)
{
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot open histogram edges: " + path);
  std::vector<double> edges;
  std::string line;
  while (std::getline(input, line))
  {
    std::istringstream row(line);
    row.imbue(std::locale::classic());
    row >> std::ws;
    if (row.eof()) continue;
    double edge;
    if (!(row >> edge) || !std::isfinite(edge))
      throw std::runtime_error("Expected a finite histogram edge: " + path);
    row >> std::ws;
    if (!row.eof())
      throw std::runtime_error("Expected one histogram edge per line: " + path);
    if (!edges.empty() && (edge <= edges.back() || !std::isfinite(edge - edges.back())))
      throw std::runtime_error("Histogram edges must be increasing with finite widths: " + path);
    edges.push_back(edge);
  }
  if (!input.eof() || input.bad() || edges.size() < 2)
    throw std::runtime_error("Expected at least two readable histogram edges: " + path);
  return edges;
}

template <class T>
static void writeHistogramArray(std::ostream& output, const std::vector<T>& values)
{
  output << '[';
  for (std::size_t index = 0; index < values.size(); ++index)
  {
    if (index != 0) output << ", ";
    output << values[index];
  }
  output << ']';
}

// Shared field names for snapshot and receiver results, matching analyze.py.
static void writePressureStatistics(std::ostream& output,
                                   const PressureExtrema& extrema,
                                   const PressureMeanVariance& moments)
{
  output << "        \"minimum_pressure\": " << extrema.minimum_pressure << ",\n"
         << "        \"maximum_pressure\": " << extrema.maximum_pressure << ",\n"
         << "        \"maximum_absolute_pressure\": "
         << extrema.maximum_absolute_pressure << ",\n"
         << "        \"mean_pressure\": " << moments.mean_pressure << ",\n"
         << "        \"pressure_variance\": " << moments.pressure_variance;
}

SEMproxy::SEMproxy(const SemProxyOptions& opt)
{
  if (!opt.histogram_edges_file.empty())
    histogram_edges_ = readHistogramEdges(opt.histogram_edges_file);
  is_in_situ_ = opt.mode == "in-situ";
  fsync_outputs_ = opt.fsync_outputs;
  phase_timers_ = !opt.no_phase_timers;
  trace_solver_steps_ = opt.trace_solver_steps;
  quiet_steps_ = opt.quiet_steps;
  extrema_backend_ = opt.extrema_backend;
  process_snapshots_ = opt.outputs != "sismograms";
  process_sismograms_ = opt.outputs != "snapshots";
  quantize_bits_ = opt.quantize_bits;
  rle_adaptive_ = opt.rle_adaptive;
  // Validation writes raw and quantized versions of the same solver field.
  is_snapshots_ = opt.quantization_reference ||
                  (opt.is_snapshots_ && !is_in_situ_ && process_snapshots_ && quantize_bits_ == 0);
  peak_pressure_ = opt.peak_pressure;
  snap_time_interval_ = opt.snap_time_interval_;
  snap_folder_ = opt.snap_folder_;

  is_slices_ = opt.is_slices_;
  slice_bin_ = opt.slice_bin_;
  slice_plane_ = opt.slice_plane_;
  slice_position_ = opt.slice_position_;
  ppm_binary_ = opt.ppm_format == "p6";
  if (is_slices_ || slice_bin_ || is_snapshots_ || peak_pressure_ || quantize_bits_ != 0)
    std::filesystem::create_directories(snap_folder_);
  
  rle_ = opt.rle;
  sismos_rle_only_ = opt.sismos_rle_only;
  rle_folder_ = opt.rle_folder;
  if (sismos_rle_only_ ||
      (rle_ && (quantize_bits_ == 0 || (process_sismograms_ && !is_in_situ_))))
  {
    std::filesystem::create_directories(rle_folder_);
    if (rle_ && process_snapshots_ && quantize_bits_ == 0)
      std::ofstream(std::filesystem::path(rle_folder_) / "rle_snapshots.csv")
          << "timestep,time_s,values,runs,raw_bytes,rle_bytes,ratio,"
             "copy_s,encode_s,write_s\n";
  }

  const int order = opt.order;
  nb_elements_[0] = opt.ex;
  nb_elements_[1] = opt.ey;
  nb_elements_[2] = opt.ez;
  nb_nodes_[0] = opt.ex * order + 1;
  nb_nodes_[1] = opt.ey * order + 1;
  nb_nodes_[2] = opt.ez * order + 1;

  const float spongex = opt.boundaries_size;
  const float spongey = opt.boundaries_size;
  const float spongez = opt.boundaries_size;
  const std::array<float, 3> sponge_size = {spongex, spongey, spongez};
  src_coord_[0] = opt.srcx;
  src_coord_[1] = opt.srcy;
  src_coord_[2] = opt.srcz;

  domain_size_[0] = opt.lx;
  domain_size_[1] = opt.ly;
  domain_size_[2] = opt.lz;

  rcv_coord_[0] = opt.rcvx;
  rcv_coord_[1] = opt.rcvy;
  rcv_coord_[2] = opt.rcvz;

  if (!process_sismograms_)
    {
      // An isolated snapshot workflow has no receiver interpolation or history.
      receiver_coords_.clear();
    }
  else if (opt.recepteur_file_.empty())
    {
      receiver_coords_.push_back(rcv_coord_);
    }
  else
    {
      std::ifstream input(opt.recepteur_file_);
      if (!input)
        throw std::runtime_error("Cannot open receiver file: " + opt.recepteur_file_);

      std::string line;
      while (std::getline(input, line))
        {
          if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
          std::istringstream values(line);
          std::array<float, 3> coords;
          std::string extra;
          if (!(values >> coords[0] >> coords[1] >> coords[2]) || values >> extra)
            throw std::runtime_error("Invalid receiver position: " + line);
          receiver_coords_.push_back(coords);
        }
      if (input.bad())
        throw std::runtime_error("Cannot read receiver file: " + opt.recepteur_file_);
      if (receiver_coords_.empty())
        throw std::runtime_error("Receiver file is empty: " + opt.recepteur_file_);
    }

  for (const auto& coords : receiver_coords_)
    for (int axis = 0; axis < 3; ++axis)
      if (!std::isfinite(coords[axis]) || coords[axis] < 0 ||
          coords[axis] >= domain_size_[axis])
        throw std::runtime_error("Receiver position outside domain");
  
  bool isModelOnNodes = opt.isModelOnNodes;
  isElastic_ = opt.isElastic;
  cout << boolalpha;
  bool isElastic = isElastic_;

  const SolverFactory::methodType methodType = getMethod(opt.method);
  const SolverFactory::implemType implemType = getImplem(opt.implem);
  const SolverFactory::meshType meshType = getMesh(opt.mesh);
  const SolverFactory::modelLocationType modelLocation =
      isModelOnNodes ? SolverFactory::modelLocationType::OnNodes
                     : SolverFactory::modelLocationType::OnElements;
  const SolverFactory::physicType physicType = SolverFactory::physicType::Acoustic;

  float lx = domain_size_[0];
  float ly = domain_size_[1];
  float lz = domain_size_[2];
  int ex = nb_elements_[0];
  int ey = nb_elements_[1];
  int ez = nb_elements_[2];

  if (meshType == SolverFactory::Struct)
  {
    switch (order)
    {
      case 1: {
        model::CartesianStructBuilder<float, int, 1> builder(
            ex, lx, ey, ly, ez, lz, isModelOnNodes);
        m_mesh = builder.getModel();
        break;
      }
      case 2: {
        model::CartesianStructBuilder<float, int, 2> builder(
            ex, lx, ey, ly, ez, lz, isModelOnNodes);
        m_mesh = builder.getModel();
        break;
      }
      case 3: {
        model::CartesianStructBuilder<float, int, 3> builder(
            ex, lx, ey, ly, ez, lz, isModelOnNodes);
        m_mesh = builder.getModel();
        break;
      }
      default:
        throw std::runtime_error(
            "Order other than 1 2 3 is not supported (semproxy)");
    }
  }
  else if (meshType == SolverFactory::Unstruct)
  {
    model::CartesianParams<float, int> param(order, ex, ey, ez, lx, ly, lz,
                                             isModelOnNodes);
    model::CartesianUnstructBuilder<float, int> builder(param);
    m_mesh = builder.getModel();
  }
  else
  {
    throw std::runtime_error("Incorrect mesh type (SEMproxy ctor.)");
  }

  // time parameters
  if (opt.autodt)
  {
    float cfl_factor = (order == 2) ? 0.5 : 0.7;
    dt_ = find_cfl_dt(cfl_factor);
  }
  else
  {
    dt_ = opt.dt;
  }
  timemax_ = opt.timemax;
  if ((is_in_situ_ || peak_pressure_ || sismos_rle_only_) &&
      (!std::isfinite(dt_) || dt_ <= 0 || !std::isfinite(timemax_) || timemax_ < dt_))
    throw std::runtime_error("Expected a finite positive dt and finite timemax >= dt");
  const float step_count = timemax_ / dt_;
  if (sismos_rle_only_ && static_cast<double>(step_count) > std::numeric_limits<std::int32_t>::max())
    throw std::runtime_error("Too many time steps for the standalone RLE sismogram");
  if (peak_pressure_ && static_cast<double>(step_count) > std::numeric_limits<int>::max())
    throw std::runtime_error("Too many time steps for the peak pressure map");
  num_sample_ = step_count;

  m_solver = SolverFactory::createSolver(methodType, implemType, meshType,
                                         modelLocation, physicType, order);
  m_solver->computeFEInit(*m_mesh, sponge_size, opt.surface_sponge,
                          opt.taper_delta);

  initFiniteElem();

  std::cout << "Number of node is " << m_mesh->getNumberOfNodes() << std::endl;
  std::cout << "Number of element is " << m_mesh->getNumberOfElements()
            << std::endl;
  std::cout << "Launching the Method " << opt.method << ", the implementation "
            << opt.implem << " and the mesh is " << opt.mesh << std::endl;
  std::cout << "Number of receivers is " << receiver_coords_.size() << std::endl;
  std::cout << "Model is on " << (isModelOnNodes ? "nodes" : "elements")
            << std::endl;
  std::cout << "Physics type is " << (isElastic ? "elastic" : "acoustic")
            << std::endl;
  std::cout << "Order of approximation will be " << order << std::endl;
  std::cout << "Time step is " << dt_ << "s" << std::endl;
  std::cout << "Simulated time is " << timemax_ << "s" << std::endl;

}

void SEMproxy::run()
{
  using Clock = std::chrono::steady_clock;
  metrics_ = {};
  mesh_saved_ = false;
  slice_nodes_.clear();
  metrics_.in_situ = is_in_situ_;
  metrics_.fsync_outputs = fsync_outputs_;
  metrics_.phase_timers = phase_timers_;
  metrics_.outputs = process_snapshots_ ? (process_sismograms_ ? "both" : "snapshots")
                                       : "sismograms";
  metrics_.node_count = m_mesh->getNumberOfNodes();
  metrics_.element_count = m_mesh->getNumberOfElements();
  metrics_.order = m_mesh->getOrder();
  metrics_.dt_seconds = dt_;
  metrics_.sample_count = num_sample_;
  metrics_.simulated_time_seconds = metrics_.sample_count * metrics_.dt_seconds;
  metrics_.snapshot_interval = snap_time_interval_;
  metrics_.receiver_count = receiver_coords_.size();
  metrics_.extrema_backend = extrema_backend_;
  metrics_.quantize_bits = quantize_bits_;
  metrics_.quantized_rle = quantize_bits_ != 0 && rle_;
  metrics_.rle_adaptive = rle_adaptive_;
  if (quantize_bits_ != 0)
    std::ofstream(std::filesystem::path(snap_folder_) / "quantized_snapshots.csv")
        << "timestep,bits,encoding,values,runs,file_bytes,ratio,"
           "quantize_s,rle_s,write_s\n";
  metrics_.rle = rle_ || sismos_rle_only_;
  metrics_.peak_pressure = peak_pressure_;
#ifdef USE_KOKKOS
  metrics_.execution_space = Kokkos::DefaultExecutionSpace::name();
  std::unique_ptr<PressureExtremaWorkspace> extrema_workspace;
  if (!extrema_backend_.empty())
    extrema_workspace = std::make_unique<PressureExtremaWorkspace>(
        m_mesh->getNumberOfNodes(), extrema_backend_ == "cpu");
#else
  metrics_.execution_space = "Vector";
#endif

#if defined(USE_KOKKOS) && defined(ENABLE_CUDA)
  // Keep the map on the GPU until the single final transfer to the host.
  using PeakField = Kokkos::View<float*, Kokkos::CudaSpace>;
#else
  using PeakField = vectorReal;
#endif
  const int node_count = metrics_.node_count;
  // Both storage types initialize the running maximum to zero.
  PeakField peak = peak_pressure_ ? allocateVector<PeakField>(node_count, "peak_pressure")
                                 : PeakField{};

  SEMsolverDataAcoustic solverData(i1, i2, myRHSTerm, pnGlobal, rhsElement,
                                   rhsWeights);

  std::ofstream statistics;
  const char* statistics_path = "statistics_in-situ.json";
  bool first_snapshot = true;
  PressureExtrema global_extrema{};
  std::vector<PressureExtrema> receiver_extrema;
  std::vector<WelfordState> receiver_moments;
  std::vector<float> receiver_pressures;
  if (is_in_situ_)
  {
    // O(receivers) storage, independent of the number of simulated time steps.
    receiver_extrema.resize(receiver_coords_.size());
    receiver_moments.resize(receiver_coords_.size());
    receiver_pressures.resize(receiver_coords_.size());
    const auto startWriteTime = Clock::now();
    statistics.open(statistics_path);
    if (!statistics) throw std::runtime_error("Cannot open in-situ statistics file");
    statistics << std::setprecision(17) << "{\n  \"snapshots\": ";
    if (process_snapshots_)
    {
      statistics << "{\n";
      if (!histogram_edges_.empty())
      {
        statistics << "    \"histogram_edges\": ";
        writeHistogramArray(statistics, histogram_edges_);
        statistics << ",\n";
      }
      statistics << "    \"per_snapshot\": [";
    }
    else
      statistics << "null";
    if (!statistics) throw std::runtime_error("Cannot write in-situ statistics file");
    metrics_.statistics_write_seconds +=
        std::chrono::duration<double>(Clock::now() - startWriteTime).count();
  }

#if defined(USE_KOKKOS) && defined(ENABLE_CUDA)
  // Keep work queued during setup out of the first computeOneStep measurement.
  Kokkos::fence("SEMproxy before first time step");
#endif
  if (trace_solver_steps_ && num_sample_ > 0)
    metrics_.solver_step_seconds.reserve(num_sample_);
  for (int indexTimeSample = 0; indexTimeSample < num_sample_;
       indexTimeSample++)
  {
    auto startComputeTime = phase_timers_ ? Clock::now() : Clock::time_point{};
    // computeOneStep attend déjà la fin des kernels Kokkos avec FENCE.
    m_solver->computeOneStep(dt_, indexTimeSample, solverData);
    if (phase_timers_)
    {
      const double stepSeconds = std::chrono::duration<double>(Clock::now() - startComputeTime).count();
      metrics_.compute_seconds += stepSeconds;
      if (trace_solver_steps_) metrics_.solver_step_seconds.push_back(stepSeconds);
    }
    
    if (peak_pressure_)
    {
      const auto start = Clock::now();
      // Visit every time step before swapping buffers, independently of snapshot output.
      const auto& pressure = solverData.m_pnGlobal;
      const int current = i1;
#ifdef USE_KOKKOS
      Kokkos::parallel_for("PeakPressure", Kokkos::RangePolicy<>(0, node_count),
                           KOKKOS_LAMBDA(const int node) {
        const float amplitude = Kokkos::abs(pressure(node, current));
        if (amplitude > peak(node) || Kokkos::isnan(amplitude))
          peak(node) = amplitude;
      });
      Kokkos::fence();
#else
      for (int node = 0; node < node_count; ++node)
      {
        const float amplitude = std::abs(pressure(node, current));
        if (amplitude > peak(node) || std::isnan(amplitude))
          peak(node) = amplitude;
      }
#endif
      metrics_.peak_update_seconds += std::chrono::duration<double>(Clock::now() - start).count();
    }

    if (is_in_situ_ && process_snapshots_ && indexTimeSample % snap_time_interval_ == 0)
    {
      const auto startAnalysisTime = Clock::now();
      // Read the solver's current buffer directly, including in Vector builds.
#ifdef USE_KOKKOS
      PressureExtrema extrema;
      if (extrema_workspace)
      {
        const auto measured = extrema_workspace->measure(solverData.m_pnGlobal, i1);
        extrema = measured.values;
        metrics_.extrema_prepare_seconds += measured.prepare_seconds;
        metrics_.extrema_compute_seconds += measured.compute_seconds;
        metrics_.extrema_result_seconds += measured.result_seconds;
        metrics_.extrema_total_seconds += measured.total_seconds;
        metrics_.extrema_input_bytes += measured.input_bytes;
        metrics_.extrema_result_bytes += measured.result_bytes;
        ++metrics_.extrema_calls;
      }
      else
        extrema = computePressureExtremaKokkos(solverData.m_pnGlobal, i1);
      const auto moments = computePressureMeanVarianceKokkos(solverData.m_pnGlobal, i1);
#else
      const auto extrema = computePressureExtremaCPU(solverData.m_pnGlobal, i1);
      const auto moments = computePressureMeanVarianceCPU(solverData.m_pnGlobal, i1);
#endif
      if (first_snapshot)
      {
        global_extrema = extrema;
      }
      else
      {
        global_extrema.minimum_pressure =
            std::min(global_extrema.minimum_pressure, extrema.minimum_pressure);
        global_extrema.maximum_pressure =
            std::max(global_extrema.maximum_pressure, extrema.maximum_pressure);
        global_extrema.maximum_absolute_pressure =
            std::max(global_extrema.maximum_absolute_pressure, extrema.maximum_absolute_pressure);
      }
      PressureHistogram histogram;
      if (!histogram_edges_.empty())
      {
        const auto startHistogramTime = Clock::now();
        histogram = computePressureHistogramCPU(solverData.m_pnGlobal, i1, histogram_edges_);
        metrics_.histogram_seconds +=
            std::chrono::duration<double>(Clock::now() - startHistogramTime).count();
        ++metrics_.histogram_count;
      }
      metrics_.snapshot_analysis_seconds +=
          std::chrono::duration<double>(Clock::now() - startAnalysisTime).count();

      // Stream reduced results instead of retaining a history of pressure fields.
      const auto startWriteTime = Clock::now();
      statistics << (first_snapshot ? "\n" : ",\n")
                 << "      {\n        \"timestep_index\": " << indexTimeSample << ",\n"
                 << "        \"time_seconds\": "
                 << (indexTimeSample + 1) * static_cast<double>(dt_) << ",\n"
                 << "        \"node_count\": " << m_mesh->getNumberOfNodes() << ",\n";
      writePressureStatistics(statistics, extrema, moments);
      if (!histogram_edges_.empty())
      {
        statistics << ",\n        \"histogram\": {\"counts\": ";
        writeHistogramArray(statistics, histogram.counts);
        statistics << ", \"below\": " << histogram.below << ", \"above\": " << histogram.above
                   << '}';
      }
      statistics << "\n      }";
      if (!statistics) throw std::runtime_error("Cannot write in-situ statistics file");
      metrics_.statistics_write_seconds +=
          std::chrono::duration<double>(Clock::now() - startWriteTime).count();
      first_snapshot = false;
    }
    else if (is_snapshots_ && indexTimeSample % snap_time_interval_ == 0)
    {
      const auto startSnapshotTime = phase_timers_ ? Clock::now() : Clock::time_point{};
      const double previousSync = metrics_.snapshot_fsync_seconds.value_or(0);
      // Vector : le solveur possède une copie distincte du champ de pression.
      // La recopier ici pour que saveSnapshot lise les résultats calculés.
      // Kokkos : les vues partagent déjà les données, aucune copie n'est requise.
#ifdef USE_VECTOR
      pnGlobal = solverData.m_pnGlobal;
#endif
      saveSnapshot(indexTimeSample);
      ++metrics_.snapshot_count;
      // La préparation de la sortie (copie Vector incluse) est comptabilisée.
      if (phase_timers_)
        metrics_.snapshot_write_seconds +=
            std::chrono::duration<double>(Clock::now() - startSnapshotTime)
                .count() - (metrics_.snapshot_fsync_seconds.value_or(0) - previousSync);
    }

    if (slice_bin_ && indexTimeSample % snap_time_interval_ == 0)
      saveBinarySlice(indexTimeSample, solverData.m_pnGlobal);

    if (is_slices_ && indexTimeSample % snap_time_interval_ == 0)
    {
      // Vector keeps the latest pressure in the solver's own array.
      saveSlice(indexTimeSample, solverData.m_pnGlobal);
    }

    if (process_snapshots_ && (quantize_bits_ != 0 || rle_) &&
        indexTimeSample % snap_time_interval_ == 0)
    {
      if (quantize_bits_ != 0)
        saveQuantizedSnapshot(indexTimeSample, solverData.m_pnGlobal);
      else
        compressSnapshotRLE(indexTimeSample, solverData.m_pnGlobal);
      // When raw and RLE files coexist, the raw write already counted this step.
      if (!is_snapshots_) ++metrics_.snapshot_count;
    }

    if (!quiet_steps_ && indexTimeSample % 50 == 0)
    {
      m_solver->outputSolutionValues(indexTimeSample, i1, rhsElement[0],
                                     solverData.m_pnGlobal, "pnGlobal");
    }

    // Interpolation is common to both workflows; analysis is timed separately.
    if (phase_timers_) startComputeTime = Clock::now();
    const int order = m_mesh->getOrder();

    for (int r = 0; r < static_cast<int>(receiver_coords_.size()); ++r)
    {
      float varnp1 = 0.0;
      for (int i = 0; i < order + 1; i++)
        {
      for (int j = 0; j < order + 1; j++)
      {
        for (int k = 0; k < order + 1; k++)
        {
          int nodeIdx = m_mesh->globalNodeIndex(rhsElementRcv[r], i, j, k);
          int globalNodeOnElement =
              i + j * (order + 1) + k * (order + 1) * (order + 1);
          varnp1 +=
              solverData.m_pnGlobal(nodeIdx, i1) *
              rhsWeightsRcv(r, globalNodeOnElement);
        }
      }
        }
      if (is_in_situ_)
        receiver_pressures[r] = varnp1;
      else
        pnAtReceiver(r, indexTimeSample) = varnp1;
    }

    if (is_in_situ_ && process_sismograms_)
    {
      metrics_.compute_seconds +=
          std::chrono::duration<double>(Clock::now() - startComputeTime).count();
      const auto startAnalysisTime = Clock::now();
      for (std::size_t r = 0; r < receiver_coords_.size(); ++r)
      {
        const double value = receiver_pressures[r];
        auto& extrema = receiver_extrema[r];
        if (receiver_moments[r].count == 0)
        {
          extrema = {value, value, std::abs(value)};
        }
        else
        {
          extrema.minimum_pressure = std::min(extrema.minimum_pressure, value);
          extrema.maximum_pressure = std::max(extrema.maximum_pressure, value);
          extrema.maximum_absolute_pressure =
              std::max(extrema.maximum_absolute_pressure, std::abs(value));
        }
        receiver_moments[r].update(value);
      }
      metrics_.sismogram_analysis_seconds +=
          std::chrono::duration<double>(Clock::now() - startAnalysisTime).count();
      startComputeTime = Clock::now();
    }

    swap(i1, i2);

    auto tmp = solverData.m_i1;
    solverData.m_i1 = solverData.m_i2;
    solverData.m_i2 = tmp;

    if (phase_timers_)
      metrics_.compute_seconds +=
          std::chrono::duration<double>(Clock::now() - startComputeTime).count();
  }


  if (peak_pressure_)
  {
#if defined(USE_KOKKOS) && defined(ENABLE_CUDA)
    // The host buffer is needed only for writing. Time the copy separately.
    auto host_peak = Kokkos::create_mirror(Kokkos::WithoutInitializing, Kokkos::HostSpace{}, peak);
    metrics_.peak_host_buffer_bytes = host_peak.size() * sizeof(float);
    const auto start = Clock::now();
    Kokkos::deep_copy(host_peak, peak);
    metrics_.peak_host_copy_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    savePeakPressure(host_peak.data(), node_count);
#else
    savePeakPressure(peak.data(), node_count);
#endif
  }

  if (!is_in_situ_ && process_sismograms_ && !sismos_rle_only_)
  {
    const auto startSismogramTime = Clock::now();
    std::ofstream sismos("sismos.bin", std::ios::binary);
    if (!sismos) throw std::runtime_error("Cannot open sismos.bin");
    // Format natif : deux int32 (récepteurs, échantillons), puis pour chaque
    // échantillon des float32 (temps, pression de chaque récepteur).
    const std::int32_t dimensions[2] = {
        static_cast<std::int32_t>(receiver_coords_.size()),
        static_cast<std::int32_t>(num_sample_)};
    sismos.write(reinterpret_cast<const char*>(dimensions), sizeof(dimensions));
    for (int sample = 0; sample < num_sample_; ++sample)
    {
      const float time = (sample + 1) * dt_;
      sismos.write(reinterpret_cast<const char*>(&time), sizeof(time));
      for (int r = 0; r < static_cast<int>(receiver_coords_.size()); ++r)
      {
        const float pressure = pnAtReceiver(r, sample);
        sismos.write(reinterpret_cast<const char*>(&pressure), sizeof(pressure));
      }
    }
    sismos.close();
    if (!sismos) throw std::runtime_error("Cannot write sismos.bin");

    metrics_.sismogram_write_seconds =
        std::chrono::duration<double>(Clock::now() - startSismogramTime).count();
    if (fsync_outputs_)
      syncOutputFile("sismos.bin", metrics_.sismogram_fsync_seconds);
    metrics_.sismogram_mb =
        static_cast<double>(std::filesystem::file_size("sismos.bin")) / 1e6;
  }

  if (!is_in_situ_ && process_sismograms_ && (rle_ || sismos_rle_only_))
    compressSismogramsRLE();

  if (is_in_situ_)
  {
    std::vector<PressureMeanVariance> receiver_results;
    if (process_sismograms_)
    {
      const auto startAnalysisTime = Clock::now();
      receiver_results.reserve(receiver_coords_.size());
      for (const auto& state : receiver_moments)
        receiver_results.push_back(finalizePressureMeanVariance(state));
      metrics_.sismogram_analysis_seconds +=
          std::chrono::duration<double>(Clock::now() - startAnalysisTime).count();
    }

    const auto startWriteTime = Clock::now();
    if (process_snapshots_)
      statistics << "\n    ],\n    \"global_extrema\": {\n"
               << "      \"minimum_pressure\": " << global_extrema.minimum_pressure << ",\n"
               << "      \"maximum_pressure\": " << global_extrema.maximum_pressure << ",\n"
               << "      \"maximum_absolute_pressure\": "
               << global_extrema.maximum_absolute_pressure << "\n"
               << "    }\n  }";
    statistics << ",\n  \"sismograms\": ";
    if (process_sismograms_)
      statistics << "{\n    \"per_receiver\": [\n";
    else
      statistics << "null";
    for (std::size_t r = 0; r < receiver_coords_.size(); ++r)
    {
      if (r != 0) statistics << ",\n";
      statistics << "      {\n        \"receiver_index\": " << r << ",\n"
                 << "        \"sample_count\": " << receiver_moments[r].count << ",\n";
      writePressureStatistics(statistics, receiver_extrema[r], receiver_results[r]);
      statistics << "\n      }";
    }
    if (process_sismograms_)
      statistics << "\n    ]\n  }";
    statistics << "\n}\n";
    statistics.close();
    if (!statistics) throw std::runtime_error("Cannot write in-situ statistics file");
    metrics_.statistics_mb =
        static_cast<double>(std::filesystem::file_size(statistics_path)) / 1e6;
    metrics_.statistics_write_seconds +=
        std::chrono::duration<double>(Clock::now() - startWriteTime).count();
    if (fsync_outputs_)
      syncOutputFile(statistics_path, metrics_.statistics_fsync_seconds);
  }

  cout << "------------------------------------------------ " << endl;
  if (!phase_timers_) return;
  cout << "\n---- Elapsed Compute Time : " << metrics_.compute_seconds
       << " seconds." << endl;
  cout << "---- Elapsed Snapshot Write Time : "
       << metrics_.snapshot_write_seconds << " seconds." << endl;
  cout << "---- Elapsed Sismogram Write Time : "
       << metrics_.sismogram_write_seconds << " seconds."
       << endl;
  cout << "------------------------------------------------ " << endl;
}

// Initialize arrays
void SEMproxy::init_arrays()
{
  cout << "Allocate host memory for source and pressure values ..." << endl;

  rhsElement = allocateVector<vectorInt>(myNumberOfRHS, "rhsElement");
  rhsWeights = allocateArray2D<arrayReal>(
      myNumberOfRHS, m_mesh->getNumberOfPointsPerElement(), "RHSWeight");
  myRHSTerm = allocateArray2D<arrayReal>(myNumberOfRHS, num_sample_, "RHSTerm");
  pnGlobal =
      allocateArray2D<arrayReal>(m_mesh->getNumberOfNodes(), 2, "pnGlobal");
  if (!process_sismograms_) return;
  const int numberOfReceivers = static_cast<int>(receiver_coords_.size());
  if (!is_in_situ_)
    pnAtReceiver = allocateArray2D<arrayReal>(numberOfReceivers, num_sample_, "pnAtReceiver");
  // Receiver
  rhsElementRcv = allocateVector<vectorInt>(numberOfReceivers, "rhsElementRcv");
  rhsWeightsRcv = allocateArray2D<arrayReal>(
       numberOfReceivers, m_mesh->getNumberOfPointsPerElement(), "RHSWeightRcv");
}

// Initialize sources
void SEMproxy::init_source()
{
  arrayReal myRHSLocation = allocateArray2D<arrayReal>(1, 3, "RHSLocation");
  // std::cout << "All source are currently are coded on element 50." <<
  // std::endl;
  std::cout << "All source are currently are coded on middle element."
            << std::endl;
  int ex = nb_elements_[0];
  int ey = nb_elements_[1];
  int ez = nb_elements_[2];

  int lx = domain_size_[0];
  int ly = domain_size_[1];
  int lz = domain_size_[2];

  // Get source element index

  int source_index = floor((src_coord_[0] * ex) / lx) +
                     floor((src_coord_[1] * ey) / ly) * ex +
                     floor((src_coord_[2] * ez) / lz) * ey * ex;

  for (int i = 0; i < 1; i++)
  {
    rhsElement[i] = source_index;
  }

  // Get coordinates of the corners of the sourc element
  float cornerCoords[8][3];
  int I = 0;
  int nodes_corner[2] = {0, m_mesh->getOrder()};
  for (int k : nodes_corner)
  {
    for (int j : nodes_corner)
    {
      for (int i : nodes_corner)
      {
        int nodeIdx = m_mesh->globalNodeIndex(rhsElement[0], i, j, k);
        cornerCoords[I][0] = m_mesh->nodeCoord(nodeIdx, 0);
        cornerCoords[I][2] = m_mesh->nodeCoord(nodeIdx, 2);
        cornerCoords[I][1] = m_mesh->nodeCoord(nodeIdx, 1);
        I++;
      }
    }
  }

  // initialize source term
  vector<float> sourceTerm =
      myUtils.computeSourceTerm(num_sample_, dt_, f0, sourceOrder);
  for (int j = 0; j < num_sample_; j++)
  {
    myRHSTerm(0, j) = sourceTerm[j];
    if (j % 100 == 0)
      cout << "Sample " << j << "\t: sourceTerm = " << sourceTerm[j] << endl;
  }

  // get element number of source term
  myElementSource = rhsElement[0];
  cout << "Element number for the source location: " << myElementSource << endl
       << endl;

  int order = m_mesh->getOrder();

  switch (order)
  {
    case 1:
      SourceAndReceiverUtils::ComputeRHSWeights<1>(cornerCoords, src_coord_,
                                                   rhsWeights);
      break;
    case 2:
      SourceAndReceiverUtils::ComputeRHSWeights<2>(cornerCoords, src_coord_,
                                                   rhsWeights);
      break;
    case 3:
      SourceAndReceiverUtils::ComputeRHSWeights<3>(cornerCoords, src_coord_,
                                                   rhsWeights);
      break;
    default:
      throw std::runtime_error("Unsupported order: " + std::to_string(order));
  }

  if (!process_sismograms_) return;

  // Receiver computation
  // int receiver_index = floor((rcv_coord_[0] * ex) / lx) +
  //                      floor((rcv_coord_[1] * ey) / ly) * ex +
  //                      floor((rcv_coord_[2] * ez) / lz) * ey * ex;

  // for (int i = 0; i < 1; i++)
  // {
  //   rhsElementRcv[i] = receiver_index;
  // }

  // Receiver computation
  arrayReal receiverWeights = allocateArray2D<arrayReal>(
                                                         1, m_mesh->getNumberOfPointsPerElement(), "receiverWeights");

  for (int r = 0; r < static_cast<int>(receiver_coords_.size()); ++r)
    {
      const auto& coords = receiver_coords_[r];
      rhsElementRcv[r] = floor((coords[0] * ex) / lx) +
        floor((coords[1] * ey) / ly) * ex +
        floor((coords[2] * ez) / lz) * ey * ex;

      float cornerCoordsRcv[8][3];
      I = 0;
      for (int k : nodes_corner)
        {
          for (int j : nodes_corner)
            {
              for (int i : nodes_corner)
                {
                  int nodeIdx = m_mesh->globalNodeIndex(rhsElementRcv[r], i, j, k);
                  cornerCoordsRcv[I][0] = m_mesh->nodeCoord(nodeIdx, 0);
                  cornerCoordsRcv[I][1] = m_mesh->nodeCoord(nodeIdx, 1);
                  cornerCoordsRcv[I][2] = m_mesh->nodeCoord(nodeIdx, 2);
                  I++;
                }
            }
        }

      switch (order)
        {
        case 1:
          SourceAndReceiverUtils::ComputeRHSWeights<1>(
                                                       cornerCoordsRcv, coords, receiverWeights);
          break;
        case 2:
          SourceAndReceiverUtils::ComputeRHSWeights<2>(
                                                       cornerCoordsRcv, coords, receiverWeights);
          break;
        case 3:
          SourceAndReceiverUtils::ComputeRHSWeights<3>(
                                                       cornerCoordsRcv, coords, receiverWeights);
          break;
        default:
          throw std::runtime_error("Unsupported order: " + std::to_string(order));
        }

      for (int n = 0; n < m_mesh->getNumberOfPointsPerElement(); ++n)
        rhsWeightsRcv(r, n) = receiverWeights(0, n);
    }
}

SolverFactory::implemType SEMproxy::getImplem(string implemArg)
{
  if (implemArg == "makutu") return SolverFactory::MAKUTU;
  if (implemArg == "shiva") return SolverFactory::SHIVA;

  throw std::invalid_argument(
      "Implentation type does not follow any valid type.");
}

SolverFactory::meshType SEMproxy::getMesh(string meshArg)
{
  if (meshArg == "cartesian") return SolverFactory::Struct;
  if (meshArg == "ucartesian") return SolverFactory::Unstruct;

  std::cout << "Mesh type found is " << meshArg << std::endl;
  throw std::invalid_argument("Mesh type does not follow any valid type.");
}

SolverFactory::methodType SEMproxy::getMethod(string methodArg)
{
  if (methodArg == "sem") return SolverFactory::SEM;
  if (methodArg == "dg") return SolverFactory::DG;

  throw std::invalid_argument("Method type does not follow any valid type.");
}

float SEMproxy::find_cfl_dt(float cfl_factor)
{
  float sqrtDim3 = 1.73;  // to change for 2d
  float min_spacing = m_mesh->getMinSpacing();
  float v_max = m_mesh->getMaxSpeed();

  float dt = cfl_factor * min_spacing / (sqrtDim3 * v_max);

  return dt;
}

std::uintmax_t SEMproxy::saveMesh(bool sync)
{
  using Clock = std::chrono::steady_clock;
  const auto start = phase_timers_ ? Clock::now() : Clock::time_point{};
  const auto path = std::filesystem::path(snap_folder_) / "mesh.bin";
  std::ofstream output(path, std::ios::binary);
  if (!output)
    throw std::runtime_error("Cannot open mesh file: " + path.string());

  // Node order is shared by mesh.bin and every pressure snapshot.
  for (int node = 0; node < m_mesh->getNumberOfNodes(); ++node)
  {
    const float coordinates[3] = {m_mesh->nodeCoord(node, 0),
                                  m_mesh->nodeCoord(node, 1),
                                  m_mesh->nodeCoord(node, 2)};
    output.write(reinterpret_cast<const char*>(coordinates), sizeof(coordinates));
  }

  output.close();
  if (!output)
    throw std::runtime_error("Cannot write mesh file: " + path.string());
  if (phase_timers_)
    metrics_.mesh_write_seconds = std::chrono::duration<double>(Clock::now() - start).count();
  if (sync)
    syncOutputFile(path, metrics_.mesh_fsync_seconds, phase_timers_);
  const auto bytes = std::filesystem::file_size(path);
  metrics_.mesh_mb = static_cast<double>(bytes) / 1e6;
  mesh_saved_ = true;
  return bytes;
}

void SEMproxy::savePeakPressure(const float* values, std::size_t node_count)
{
  using Clock = std::chrono::steady_clock;
  for (std::size_t node = 0; node < node_count; ++node)
    if (!std::isfinite(values[node]))
      throw std::runtime_error("Nonfinite value in peak pressure map");

  const auto start = Clock::now();
  // Snapshots may have already written and accounted for this same mesh.
  if (!mesh_saved_) metrics_.peak_mesh_bytes = saveMesh();
  const auto path = std::filesystem::path(snap_folder_) / "peak_pressure.bin";
  std::ofstream output(path, std::ios::binary);
  if (!output) throw std::runtime_error("Cannot open " + path.string());
  output.write(reinterpret_cast<const char*>(values), node_count * sizeof(float));
  output.close();
  if (!output) throw std::runtime_error("Cannot write " + path.string());
  metrics_.peak_field_bytes = std::filesystem::file_size(path);
  metrics_.peak_write_seconds = std::chrono::duration<double>(Clock::now() - start).count();
}

void SEMproxy::saveSnapshot(int timestep)
{
  if (!mesh_saved_)
  {
    metrics_.snapshot_mb += static_cast<double>(saveMesh(fsync_outputs_)) / 1e6;
    if (metrics_.mesh_fsync_seconds)
      metrics_.snapshot_fsync_seconds = metrics_.mesh_fsync_seconds;
  }

  const auto path = std::filesystem::path(snap_folder_) /
    ("snapshot_" + std::to_string(timestep) + ".bin");
  std::ofstream output(path, std::ios::binary);
  if (!output)
    throw std::runtime_error("Cannot open snapshot file: " + path.string());

  const int nodeCount = m_mesh->getNumberOfNodes();
  const float* pressures = nullptr;
#ifdef USE_KOKKOS
  // A unit node stride makes the current time column directly writable (LayoutLeft).
  if (pnGlobal.stride_0() == 1)
    pressures = &pnGlobal(0, i1);
#endif
  if (!pressures)
  {
    // Pack Vector rows or interleaved time columns in mesh.bin node order.
    snapshot_buffer_.resize(nodeCount);
    for (int node = 0; node < nodeCount; ++node)
      snapshot_buffer_[node] = pnGlobal(node, i1);
    pressures = snapshot_buffer_.data();
  }
  output.write(reinterpret_cast<const char*>(pressures), nodeCount * sizeof(float));

  output.close();
  if (!output)
    throw std::runtime_error("Cannot write snapshot file: " + path.string());
  if (fsync_outputs_)
    syncOutputFile(path, metrics_.snapshot_fsync_seconds, phase_timers_);
  // Compter uniquement les fichiers sauvegardés pendant cette exécution.
  metrics_.snapshot_mb +=
      static_cast<double>(std::filesystem::file_size(path)) / 1e6;
}


void SEMproxy::selectSliceNodes()
{
  // Both outputs use the closest existing GLL plane, without interpolation.
  const int normal = slice_plane_ == "xy" ? 2 : (slice_plane_ == "xz" ? 1 : 0);
  const float wanted = slice_position_ >= 0 ? slice_position_
                                            : m_mesh->domainSize(normal) / 2;
  float position = m_mesh->nodeCoord(0, normal);
  for (int node = 1; node < m_mesh->getNumberOfNodes(); ++node)
  {
    const float c = m_mesh->nodeCoord(node, normal);
    if (std::abs(c - wanted) < std::abs(position - wanted)) position = c;
  }
  const float tol = 1e-3f * m_mesh->getMinSpacing();
  for (int node = 0; node < m_mesh->getNumberOfNodes(); ++node)
    if (std::abs(m_mesh->nodeCoord(node, normal) - position) <= tol)
      slice_nodes_.push_back(node);
  if (slice_nodes_.empty())
    throw std::runtime_error("No nodes found on the selected slice");
  metrics_.slice_position = position;
}

void SEMproxy::saveBinarySlice(int timestep, const arrayReal& pressure)
{
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  const bool first = metrics_.slice_count == 0;
  std::vector<float> coordinates;
  if (first)
  {
    if (slice_nodes_.empty()) selectSliceNodes();
    metrics_.slice_plane = slice_plane_;
    metrics_.slice_node_count = slice_nodes_.size();
    slice_pressures_.resize(slice_nodes_.size());
    // Same XYZ layout as mesh.bin, in the order used for each pressure array.
    coordinates.reserve(3 * slice_nodes_.size());
    for (int node : slice_nodes_)
      for (int axis = 0; axis < 3; ++axis)
        coordinates.push_back(m_mesh->nodeCoord(node, axis));
  }
  for (std::size_t i = 0; i < slice_nodes_.size(); ++i)
    slice_pressures_[i] = pressure(slice_nodes_[i], i1);
  const auto extracted = Clock::now();
  metrics_.slice_extraction_seconds += std::chrono::duration<double>(extracted - start).count();
  const double previousSync = metrics_.slice_fsync_seconds.value_or(0);

  const auto write = [this](const std::string& name, const std::vector<float>& values) {
    const auto path = std::filesystem::path(snap_folder_) / name;
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Cannot open " + path.string());
    output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    output.close();
    if (!output) throw std::runtime_error("Cannot write " + path.string());
    if (fsync_outputs_)
      syncOutputFile(path, metrics_.slice_fsync_seconds);
    metrics_.slice_mb += static_cast<double>(std::filesystem::file_size(path)) / 1e6;
  };
  if (first) write("slice_mesh.bin", coordinates);
  write("slice_" + std::to_string(timestep) + ".bin", slice_pressures_);
  metrics_.slice_write_seconds += std::chrono::duration<double>(Clock::now() - extracted).count()
                                 - (metrics_.slice_fsync_seconds.value_or(0) - previousSync);
  ++metrics_.slice_count;
}

void SEMproxy::saveSlice(int timestep, const arrayReal& pressure)
{
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  if (slice_nodes_.empty()) selectSliceNodes();

  const int a0 = (slice_plane_ == "yz") ? 1 : 0;
  const int a1 = (slice_plane_ == "xy") ? 1 : 2;

  std::vector<SliceNode> nodes;
  nodes.reserve(slice_nodes_.size());
  for (int node : slice_nodes_)
    nodes.push_back({m_mesh->nodeCoord(node, a0),
                     m_mesh->nodeCoord(node, a1),
                     pressure(node, i1)});

  const auto path = std::filesystem::path(snap_folder_) /
    ("slice_" + std::to_string(timestep) + ".ppm");
  const auto extracted = Clock::now();
  const auto timing = writeSlicePPM(path.string(), nodes, 512, 512, ppm_binary_, fsync_outputs_);
  const auto bytes = std::filesystem::file_size(path);
  const double extraction = std::chrono::duration<double>(extracted - start).count();
  ++metrics_.ppm_count;
  metrics_.ppm_position = metrics_.slice_position;
  metrics_.ppm_extraction_seconds += extraction;
  metrics_.ppm_render_seconds += timing.render_seconds;
  metrics_.ppm_write_seconds += timing.write_seconds;
  metrics_.ppm_bytes += bytes;
  if (fsync_outputs_)
    metrics_.ppm_fsync_seconds = metrics_.ppm_fsync_seconds.value_or(0) + timing.fsync_seconds;
  // Keep the existing P3/P6 aggregate timer and record the subphases separately.
  metrics_.snapshot_write_seconds += std::chrono::duration<double>(Clock::now() - start).count()
                                     - timing.fsync_seconds;
  metrics_.snapshot_mb += static_cast<double>(bytes) / 1e6;
}
void SEMproxy::saveQuantizedSnapshot(int timestep, const arrayReal& pressure)
{
  if (quantize_bits_ == 8)
    writeQuantizedSnapshot<std::uint8_t>(timestep, pressure);
  else
    writeQuantizedSnapshot<std::uint16_t>(timestep, pressure);
}

template <class Code>
void SEMproxy::writeQuantizedSnapshot(int timestep, const arrayReal& pressure)
{
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  const auto extrema = computePressureExtremaCPU(pressure, i1);
  const float minimum = static_cast<float>(extrema.minimum_pressure);
  const float maximum = static_cast<float>(extrema.maximum_pressure);
  const double range = extrema.maximum_pressure - extrema.minimum_pressure;
  const int count = m_mesh->getNumberOfNodes();
  std::vector<Code> codes(count);
  // Double arithmetic avoids overflow when finite float32 bounds have opposite signs.
  if (range > 0)
  {
    constexpr double levels = std::numeric_limits<Code>::max();
    for (int node = 0; node < count; ++node)
    {
      const double fraction = (static_cast<double>(pressure(node, i1)) - minimum) / range;
      codes[node] = static_cast<Code>(std::lround(fraction * levels));
    }
  }
  metrics_.quantize_seconds += std::chrono::duration<double>(Clock::now() - start).count();

  const double quantizeSeconds =
      std::chrono::duration<double>(Clock::now() - start).count();

  std::vector<Run<Code>> runs;
  double rleSeconds = 0;
  if (rle_)
  {
    start = Clock::now();
    runs = rleEncode(codes.data(), codes.size());
    rleSeconds = std::chrono::duration<double>(Clock::now() - start).count();
    metrics_.quantized_rle_seconds += rleSeconds;
  }
  // Adaptive mode: once the wave fills the domain, runs get short and RLE
  // becomes larger than the plain codes. The header flag tells the reader
  // which encoding was kept, so each snapshot can choose the smaller one.
  bool useRle = rle_;
  if (rle_ && rle_adaptive_)
    useRle = sizeof(std::uint64_t) + rleBytes(runs) < codes.size() * sizeof(Code);
  if (useRle) ++metrics_.rle_used_count;

  start = Clock::now();
  if (!mesh_saved_) metrics_.snapshot_mb += static_cast<double>(saveMesh()) / 1e6;
  const auto path = std::filesystem::path(snap_folder_) /
                    ("snapshot_" + std::to_string(timestep) + ".qbin");
  std::ofstream output(path, std::ios::binary);
  if (!output) throw std::runtime_error("Cannot open " + path.string());

  // Native byte order, as in mesh.bin. Write header fields without struct padding.
  const std::uint8_t bits = static_cast<std::uint8_t>(quantize_bits_);
  const std::uint8_t encoding = useRle ? 1 : 0;
  output.write(reinterpret_cast<const char*>(&bits), sizeof(bits));
  output.write(reinterpret_cast<const char*>(&encoding), sizeof(encoding));
  output.write(reinterpret_cast<const char*>(&minimum), sizeof(minimum));
  output.write(reinterpret_cast<const char*>(&maximum), sizeof(maximum));
  if (useRle)
    rleWrite(output, runs);
  else
    output.write(reinterpret_cast<const char*>(codes.data()), codes.size() * sizeof(Code));
  output.close();
  if (!output) throw std::runtime_error("Cannot write " + path.string());

  const auto bytes = std::filesystem::file_size(path);
  metrics_.quantized_snapshot_bytes += bytes;
  metrics_.snapshot_mb += bytes / 1e6;
  ++metrics_.quantized_snapshot_count;
  const double writeSeconds =
      std::chrono::duration<double>(Clock::now() - start).count();
  metrics_.snapshot_write_seconds += writeSeconds;

  // One line per snapshot: ratio over time (float32 size / file size).
  std::ofstream csv(std::filesystem::path(snap_folder_) / "quantized_snapshots.csv",
                    std::ios::app);
  csv << std::setprecision(9) << timestep << ',' << quantize_bits_ << ','
      << (useRle ? "rle" : "plain") << ',' << count << ','
      << (useRle ? runs.size() : 0) << ',' << bytes << ','
      << double(count) * sizeof(float) / bytes << ',' << quantizeSeconds << ','
      << rleSeconds << ',' << writeSeconds << '\n';
}

void SEMproxy::compressSnapshotRLE(int timestep, const arrayReal& pressure)
{
  using Clock = std::chrono::steady_clock;
  const int nbNodes = m_mesh->getNumberOfNodes();

  // 1. Copy the newest field (column i1) into a contiguous host buffer.
  //    computeOneStep() ends with a fence, so the GPU work is finished.
  auto start = Clock::now();
  rle_buffer_.resize(nbNodes);
  for (int node = 0; node < nbNodes; ++node) rle_buffer_[node] = pressure(node, i1);
  const double copySeconds =
      std::chrono::duration<double>(Clock::now() - start).count();

  // 2. Encode.
  start = Clock::now();
  const auto runs = rleEncode(rle_buffer_.data(), rle_buffer_.size());
  const double encodeSeconds =
      std::chrono::duration<double>(Clock::now() - start).count();

  // 3. Write the compressed field.
  start = Clock::now();
  const auto path = std::filesystem::path(rle_folder_) /
                    ("snapshot_" + std::to_string(timestep) + ".rle");
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("Cannot open " + path.string());
  rleWrite(out, runs);
  out.close();
  if (!out) throw std::runtime_error("Cannot write " + path.string());
  const double writeSeconds =
      std::chrono::duration<double>(Clock::now() - start).count();

  // 4. Record one line per snapshot (ratio over time) and the totals.
  const std::size_t rawBytes = rle_buffer_.size() * sizeof(float);
  const std::size_t rleBytesWritten = std::filesystem::file_size(path);
  std::ofstream csv(std::filesystem::path(rle_folder_) / "rle_snapshots.csv",
                    std::ios::app);
  csv << std::setprecision(9) << timestep << ',' << (timestep + 1) * dt_ << ','
      << nbNodes << ',' << runs.size() << ',' << rawBytes << ','
      << rleBytesWritten << ',' << double(rawBytes) / rleBytesWritten << ','
      << copySeconds << ',' << encodeSeconds << ',' << writeSeconds << '\n';

  ++metrics_.rle_snapshot_count;
  metrics_.rle_copy_seconds += copySeconds;
  metrics_.rle_encode_seconds += encodeSeconds;
  metrics_.rle_write_seconds += writeSeconds;
  metrics_.rle_snapshot_raw_mb += rawBytes / 1e6;
  metrics_.rle_snapshot_mb += rleBytesWritten / 1e6;
}

void SEMproxy::compressSismogramsRLE()
{
  using Clock = std::chrono::steady_clock;
  const int nbReceivers = static_cast<int>(receiver_coords_.size());

  std::ofstream csv;
  if (!sismos_rle_only_)
  {
    csv.open(std::filesystem::path(rle_folder_) / "rle_sismograms.csv");
    csv << "receiver,values,runs,raw_bytes,rle_bytes,ratio,encode_s\n";
  }
  const auto path = std::filesystem::path(rle_folder_) / "sismos.rle";
  auto start = Clock::now();
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("Cannot open " + path.string());
  if (sismos_rle_only_)
  {
    // The legacy stream has no header. Here sample i has time (i + 1) * dt.
    const std::int32_t dimensions[2] = {nbReceivers, num_sample_};
    out.write(reinterpret_cast<const char*>(dimensions), sizeof(dimensions));
    out.write(reinterpret_cast<const char*>(&dt_), sizeof(dt_));
    metrics_.rle_sismogram_header_bytes = sizeof(dimensions) + sizeof(dt_);
  }
  metrics_.rle_sismogram_write_seconds =
      std::chrono::duration<double>(Clock::now() - start).count();

  start = Clock::now();
  std::vector<float> signal(num_sample_);
  metrics_.rle_sismogram_prepare_seconds =
      std::chrono::duration<double>(Clock::now() - start).count();
  std::size_t rawBytes = 0;
  for (int r = 0; r < nbReceivers; ++r)
  {
    start = Clock::now();
    for (int s = 0; s < num_sample_; ++s) signal[s] = pnAtReceiver(r, s);
    metrics_.rle_sismogram_prepare_seconds +=
        std::chrono::duration<double>(Clock::now() - start).count();

    start = Clock::now();
    const auto runs = rleEncode(signal.data(), signal.size());
    const double encodeSeconds =
        std::chrono::duration<double>(Clock::now() - start).count();

    start = Clock::now();
    rleWrite(out, runs);  // one block per receiver, in receiver order
    metrics_.rle_sismogram_write_seconds +=
        std::chrono::duration<double>(Clock::now() - start).count();

    const std::size_t raw = signal.size() * sizeof(float);
    const std::size_t encoded = sizeof(std::uint64_t) + rleBytes(runs);
    rawBytes += raw;
    metrics_.rle_sismogram_encode_seconds += encodeSeconds;
    if (!sismos_rle_only_)
      csv << std::setprecision(9) << r << ',' << signal.size() << ','
          << runs.size() << ',' << raw << ',' << encoded << ','
          << double(raw) / encoded << ',' << encodeSeconds << '\n';
  }
  start = Clock::now();
  out.close();
  metrics_.rle_sismogram_write_seconds +=
      std::chrono::duration<double>(Clock::now() - start).count();
  if (!out) throw std::runtime_error("Cannot write " + path.string());
  metrics_.rle_sismogram_raw_mb = rawBytes / 1e6;
  metrics_.rle_sismogram_raw_file_mb =
      (2 * sizeof(std::int32_t) + num_sample_ * sizeof(float) + rawBytes) / 1e6;
  metrics_.rle_sismogram_mb = std::filesystem::file_size(path) / 1e6;
}
