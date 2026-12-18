#include "sem_proxy.h"

#include <cartesian_struct_builder.h>
#include <cartesian_unstruct_builder.h>
#include <sem_solver_acoustic.h>
#include <source_and_receiver_utils.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cxxopts.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <variant>

#include "run_metrics.h"

using namespace SourceAndReceiverUtils;

SEMproxy::SEMproxy(const SemProxyOptions& opt)
{
  t_ctor_start_ = std::chrono::steady_clock::now();
  metrics_file_ = opt.metrics_file;
  metrics_csv_ = opt.metrics_csv;
  run_label_ = opt.run_label;
  is_statistics_ = opt.stats;
  stats_interval_ = opt.stats_interval > 0 ? opt.stats_interval
                                           : opt.snap_interval;
  if (stats_interval_ <= 0) stats_interval_ = 10;
  stats_folder_ = opt.stats_folder;
  print_interval_ = opt.print_interval;
  if (is_statistics_) std::filesystem::create_directories(stats_folder_);
  opt_implem_ = opt.implem;
  opt_method_ = opt.method;
  opt_mesh_ = opt.mesh;
  // ppm_time_interval = (is_ppm ? opt.ppm_time_interval : 0);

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

  loadReceivers(opt);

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
            "Order other than 1 2 3 is not supported ()");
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
    throw std::runtime_error("Incorrect mesh type ( ctor.)");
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
  // Round to the nearest integer: 1.5f / 0.001f = 1499.9999 in float,
  // so a plain int conversion would drop the last time step.
  num_sample_ = static_cast<int>(std::lround(timemax_ / dt_));

  m_solver = SolverFactory::createSolver(methodType, implemType, meshType,
                                         modelLocation, physicType, order);
  m_solver->computeFEInit(*m_mesh, sponge_size, opt.surface_sponge,
                          opt.taper_delta);

  initFiniteElem();

  initSnapshots(opt);
  initSlices(opt);
  initInsitu(opt);
  initPpm(opt);

  std::cout << "Number of node is " << m_mesh->getNumberOfNodes() << std::endl;
  std::cout << "Number of element is " << m_mesh->getNumberOfElements()
            << std::endl;
  std::cout << "Launching the Method " << opt.method << ", the implementation "
            << opt.implem << " and the mesh is " << opt.mesh << std::endl;
  std::cout << "Model is on " << (isModelOnNodes ? "nodes" : "elements")
            << std::endl;
  std::cout << "Physics type is " << (isElastic ? "elastic" : "acoustic")
            << std::endl;
  std::cout << "Order of approximation will be " << order << std::endl;
  std::cout << "Time step is " << dt_ << "s" << std::endl;
  std::cout << "Simulated time is " << timemax_ << "s" << std::endl;

  t_init_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                            t_ctor_start_)
                  .count();

}

void SEMproxy::run()
{
  std::chrono::steady_clock::time_point startComputeTime, startOutputTime,
      totalComputeTime, totalOutputTime;

  SEMsolverDataAcoustic solverData(i1, i2, myRHSTerm, pnGlobal, rhsElement,
                                   rhsWeights);
  const auto runStart = std::chrono::steady_clock::now();

  for (int indexTimeSample = 0; indexTimeSample < num_sample_;
       indexTimeSample++)
  {
    startComputeTime = std::chrono::steady_clock::now();
    m_solver->computeOneStep(dt_, indexTimeSample, solverData);
#ifdef USE_KOKKOS
    Kokkos::fence();
#endif
    totalComputeTime += std::chrono::steady_clock::now() - startComputeTime;
    t_compute_s_ += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - startComputeTime)
                        .count();

    // ---- B1 : stats in-situ, chrono séparé ----
    if (is_statistics_ && indexTimeSample % stats_interval_ == 0)
    {
      const auto statisticsStart = std::chrono::steady_clock::now();
      const bool first = (statistics_samples_ == 0);
      statistics_samples_++;
      const int nbStatNodes = m_mesh->getNumberOfNodes();
#ifdef USE_KOKKOS
      const auto pn = pnGlobal;
      const auto maxs = pnMaxs;
      const auto mins = pnMins;
      const auto means = pnMeans;
      const auto medians = pnMedians;
      const int col = i1;
      Kokkos::parallel_for(
          "pressure_statistics", nbStatNodes, KOKKOS_LAMBDA(const int i) {
            const float current = pn(i, col);
            if (first || current > maxs(i, 0)) maxs(i, 0) = current;
            if (first || current < mins(i, 0)) mins(i, 0) = current;
            means(i, 0) += current;
            // B2 : pas adapté à l'étendue locale, calculé après max/min
            const float step = 0.05f * (maxs(i, 0) - mins(i, 0));
            if (current > medians(i, 0))      medians(i, 0) += step;
            else if (current < medians(i, 0)) medians(i, 0) -= step;
          });
      Kokkos::fence();
#else
      for (int i = 0; i < nbStatNodes; i++)
      {
        const float current = pnGlobal(i, i1);
        if (first || current > pnMaxs(i, 0)) pnMaxs(i, 0) = current;
        if (first || current < pnMins(i, 0)) pnMins(i, 0) = current;
        pnMeans(i, 0) += current;
        const float step = 0.05f * (pnMaxs(i, 0) - pnMins(i, 0));
        if (current > pnMedians(i, 0))      pnMedians(i, 0) += step;
        else if (current < pnMedians(i, 0)) pnMedians(i, 0) -= step;
      }
#endif
      statistics_compute_seconds_ += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - statisticsStart).count();
    }

    startOutputTime = std::chrono::steady_clock::now();

    if (print_interval_ > 0 && indexTimeSample % print_interval_ == 0)
      m_solver->outputSolutionValues(indexTimeSample, i1, rhsElement[0],
                                     pnGlobal, "pnGlobal");

    if (is_snapshots_ && indexTimeSample % snap_time_interval_ == 0)
      saveSnapshot(indexTimeSample);

    if (is_slices_ && indexTimeSample % slice_interval_ == 0)
    {
      saveSlice(indexTimeSample);
    }

    if (insitu_field_on_ && indexTimeSample % insitu_interval_ == 0)
    {
      insituField(indexTimeSample);
    }

    if (ppm_ && indexTimeSample % ppm_interval_ == 0) {
      savePPM(indexTimeSample);
    }

    // ---- Pression aux récepteurs ----
    const int order = m_mesh->getOrder();
    // computeOneStep() writes the new field p(n+1) into column i1; column i2
    // still holds p(n). Read i1, like the snapshots, slices and stats, so that
    // sample indexTimeSample of a sismogram and snapshot_<indexTimeSample> are
    // the same time step.
    const auto startReceivers = std::chrono::steady_clock::now();
    for (int r = 0; r < static_cast<int>(rcv_coords_.size()); r++)
    {
      float varnp1 = 0.0;
      for (int i = 0; i < order + 1; i++)
        for (int j = 0; j < order + 1; j++)
          for (int k = 0; k < order + 1; k++)
          {
            int nodeIdx = m_mesh->globalNodeIndex(rhsElementRcv[r], i, j, k);
            int globalNodeOnElement =
                i + j * (order + 1) + k * (order + 1) * (order + 1);
            varnp1 +=
                pnGlobal(nodeIdx, i1) * rhsWeightsRcv(r, globalNodeOnElement);
          }
      pnAtReceiver(r, indexTimeSample) = varnp1;
      if (insitu_stats_on_)
      {
        const auto ts = std::chrono::steady_clock::now();
        insitu_sismo_[r].add(varnp1, indexTimeSample * dt_);
        insitu_sismo_s_ += std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - ts).count();
      }
    }
    t_receivers_s_ += std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - startReceivers)
                          .count();

    // ---- B3 : vitesse in-situ, max |p| par récepteur en flux ----
    {
      const auto tsp = std::chrono::steady_clock::now();
      const int nRcv = static_cast<int>(rcv_coords_.size());
      if (static_cast<int>(speed_peak_abs_.size()) != nRcv)
        speed_peak_abs_.assign(nRcv, 0.0f);
      for (int r = 0; r < nRcv; r++)
      {
        const float a = std::fabs(pnAtReceiver(r, indexTimeSample));
        if (a > speed_peak_abs_[r]) speed_peak_abs_[r] = a;
      }
      t_speed_s_ += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - tsp).count();
    }

    if (insitu_svd_on_)
    {
      const auto tsv = std::chrono::steady_clock::now();
      std::vector<double> col(rcv_coords_.size());
      for (size_t r = 0; r < col.size(); r++)
        col[r] = pnAtReceiver(r, indexTimeSample);
      insitu_gram_->add(col);
      insitu_svd_s_ += std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - tsv).count();
    }

    swap(i1, i2);
    auto tmp = solverData.m_i1;
    solverData.m_i1 = solverData.m_i2;
    solverData.m_i2 = tmp;

    totalOutputTime += std::chrono::steady_clock::now() - startOutputTime;
  }

  // ---- B3 : régression t = t0 + d/c ----
  {
    const auto tsp = std::chrono::steady_clock::now();
    double n = 0, sd = 0, st = 0, sdd = 0, sdt = 0, stt = 0;
    for (size_t r = 0; r < rcv_coords_.size(); r++)
    {
      if (speed_peak_abs_.empty() || speed_peak_abs_[r] <= 0.0f) continue;
      const float thr = speed_rel_ * speed_peak_abs_[r];
      int it = 0;
      while (it < num_sample_ && std::fabs(pnAtReceiver(r, it)) <= thr) it++;
      const double d = std::sqrt(std::pow(rcv_coords_[r][0] - src_coord_[0], 2) +
                                 std::pow(rcv_coords_[r][1] - src_coord_[1], 2) +
                                 std::pow(rcv_coords_[r][2] - src_coord_[2], 2));
      const double t = it * static_cast<double>(dt_);
      n += 1; sd += d; st += t; sdd += d * d; sdt += d * t; stt += t * t;
    }
    const double vd = n * sdd - sd * sd;
    if (n >= 3 && vd > 0)
    {
      const double slope = (n * sdt - sd * st) / vd;  // = 1/c
      speed_t0_ = (st - slope * sd) / n;
      const double vt = n * stt - st * st;
      speed_r2_ = vt > 0 ? (n * sdt - sd * st) * (n * sdt - sd * st) / (vd * vt) : 0.0;
      if (slope > 0) speed_c_ = 1.0 / slope;
    }
    t_speed_s_ += std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - tsp).count();
    std::cout << "---- In-situ speed : c = " << speed_c_ << " m/s (t0 = "
              << speed_t0_ << " s, r2 = " << speed_r2_ << ", "
              << static_cast<int>(n) << " receivers)" << std::endl;
  }

  if (is_sismos_) saveSismos();
  finishInsitu();
  // B3 : ancien printf("Wave-speed ...") supprimé

  if (is_statistics_)
  {
    saveField(pnMaxs, stats_folder_ + "/pnMaxs_field.bin", "Max");
    saveField(pnMins, stats_folder_ + "/pnMins_field.bin", "Min");
    // pnMeans holds the sum of the samples: divide by their number
    saveField(pnMeans, stats_folder_ + "/pnMeans_field.bin", "Mean",
              static_cast<float>(std::max(1, statistics_samples_)));
    saveField(pnMedians, stats_folder_ + "/pnMedians_field.bin", "Median");
  }

  t_run_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           runStart).count();

  float kerneltime_ms = time_point_cast<microseconds>(totalComputeTime)
                            .time_since_epoch().count();
  float outputtime_ms =
      time_point_cast<microseconds>(totalOutputTime).time_since_epoch().count();

  cout << "------------------------------------------------ " << endl;
  cout << "\n---- Elapsed Kernel Time : " << kerneltime_ms / 1E6 << " seconds." << endl;
  cout << "---- Elapsed Output Time : " << outputtime_ms / 1E6 << " seconds." << endl;
  if (is_sismos_)
    cout << "---- Sismograms         : " << rcv_coords_.size() << " receivers, "
         << rcv_coords_.size() * num_sample_ * sizeof(float) << " bytes, "
         << sismo_write_seconds_ << " seconds." << endl;
  if (is_slices_)
    cout << "---- Slices              : " << slice_count_ << " files, "
         << slice_bytes_ << " bytes (" << slice_nodes_ << " nodes each), "
         << slice_extract_seconds_ << " s extract, " << slice_host_copy_seconds_
         << " s copy, " << slice_write_seconds_ << " s write." << endl;
  if (is_snapshots_)
    cout << "---- Snapshots           : " << snap_count_ << " files, "
         << snap_bytes_ << " bytes, " << snap_write_seconds_ << " seconds." << endl;
  cout << "---- Snapshot Host Copy Time : " << snap_host_copy_seconds_ << " seconds." << endl;
  cout << "---- Snapshot File Write Time : " << snap_write_seconds_ << " seconds." << endl;
  cout << "---- In Situ Statistics Compute Time : " << statistics_compute_seconds_ << " seconds." << endl;
  cout << "---- In Situ Statistics Host Copy Time : " << statistics_host_copy_seconds_ << " seconds." << endl;
  cout << "---- In Situ Statistics File Write Time : " << statistics_write_seconds_ << " seconds." << endl;
  cout << "---- Snapshot Bytes : " << snap_bytes_ << endl;
  unsigned long long in_situ_b = 0;
  if (is_statistics_)
    in_situ_b = static_cast<unsigned long long>(m_mesh->getNumberOfNodes()) * 4 * sizeof(float);
  cout << "---- In Situ Bytes : " << in_situ_b << endl;
  cout << "---- In Situ Statistics Samples : " << statistics_samples_ << endl;

  // ---- B5 : vrai volume des slices + équivalent en snapshots complets ----
  if (is_slices_)
  {
    const unsigned long long full_equiv =
        static_cast<unsigned long long>(slice_count_) *
        m_mesh->getNumberOfNodes() * sizeof(float);
    cout << "---- Slice Bytes Total : " << slice_bytes_
         << " (full snapshots at the same steps: " << full_equiv << ", ratio "
         << (slice_bytes_ ? double(full_equiv) / slice_bytes_ : 0.0) << "x)" << endl;
  }

  cout << "------------------------------------------------ " << endl;
  writeMetrics();
}

void SEMproxy::init_arrays()
{
  cout << "Allocate host memory for source and pressure values ..." << endl;

  rhsElement = allocateVector<vectorInt>(myNumberOfRHS, "rhsElement");
  rhsWeights = allocateArray2D<arrayReal>(
      myNumberOfRHS, m_mesh->getNumberOfPointsPerElement(), "RHSWeight");
  myRHSTerm = allocateArray2D<arrayReal>(myNumberOfRHS, num_sample_, "RHSTerm");
  pnGlobal =
      allocateArray2D<arrayReal>(m_mesh->getNumberOfNodes(), 2, "pnGlobal");
  const int nbReceivers = static_cast<int>(rcv_coords_.size());
  pnAtReceiver =
      allocateArray2D<arrayReal>(nbReceivers, num_sample_, "pnAtReceiver");
  rhsElementRcv = allocateVector<vectorInt>(nbReceivers, "rhsElementRcv");
  rhsWeightsRcv = allocateArray2D<arrayReal>(
      nbReceivers, m_mesh->getNumberOfPointsPerElement(), "RHSWeightRcv");

  if (is_statistics_)
  {
    pnMaxs = allocateArray2D<arrayReal>(m_mesh->getNumberOfNodes(), 1, "pnMaxs");
    pnMins = allocateArray2D<arrayReal>(m_mesh->getNumberOfNodes(), 1, "pnMins");
    pnMeans = allocateArray2D<arrayDouble>(m_mesh->getNumberOfNodes(), 1, "pnMeans");
    pnMedians = allocateArray2D<arrayReal>(m_mesh->getNumberOfNodes(), 1, "pnMedians");
  }
}

void SEMproxy::init_source()
{
  arrayReal myRHSLocation = allocateArray2D<arrayReal>(1, 3, "RHSLocation");
  std::cout << "All source are currently are coded on middle element."
            << std::endl;
  int ex = nb_elements_[0];
  int ey = nb_elements_[1];
  int ez = nb_elements_[2];

  int lx = domain_size_[0];
  int ly = domain_size_[1];
  int lz = domain_size_[2];

  int source_index = floor((src_coord_[0] * ex) / lx) +
                     floor((src_coord_[1] * ey) / ly) * ex +
                     floor((src_coord_[2] * ez) / lz) * ey * ex;

  for (int i = 0; i < 1; i++)
  {
    rhsElement[i] = source_index;
  }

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

  vector<float> sourceTerm =
      myUtils.computeSourceTerm(num_sample_, dt_, f0, sourceOrder);
  for (int j = 0; j < num_sample_; j++)
  {
    myRHSTerm(0, j) = sourceTerm[j];
    if (j % 100 == 0)
      cout << "Sample " << j << "\t: sourceTerm = " << sourceTerm[j] << endl;
  }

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

  for (int r = 0; r < static_cast<int>(rcv_coords_.size()); r++)
  {
    const std::array<float, 3>& rcv = rcv_coords_[r];

    int receiver_index = std::min<int>(floor((rcv[0] * ex) / lx), ex - 1) +
                         std::min<int>(floor((rcv[1] * ey) / ly), ey - 1) * ex +
                         std::min<int>(floor((rcv[2] * ez) / lz), ez - 1) * ey *
                             ex;
    rhsElementRcv[r] = receiver_index;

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
          cornerCoordsRcv[I][2] = m_mesh->nodeCoord(nodeIdx, 2);
          cornerCoordsRcv[I][1] = m_mesh->nodeCoord(nodeIdx, 1);
          I++;
        }
      }
    }

    switch (order)
    {
      case 1:
        SourceAndReceiverUtils::ComputeRHSWeights<1>(cornerCoordsRcv, rcv,
                                                     rhsWeightsRcv, r);
        break;
      case 2:
        SourceAndReceiverUtils::ComputeRHSWeights<2>(cornerCoordsRcv, rcv,
                                                     rhsWeightsRcv, r);
        break;
      case 3:
        SourceAndReceiverUtils::ComputeRHSWeights<3>(cornerCoordsRcv, rcv,
                                                     rhsWeightsRcv, r);
        break;
      default:
        throw std::runtime_error("Unsupported order: " +
                                 std::to_string(order));
    }
  }
}

void SEMproxy::loadReceivers(const SemProxyOptions& opt)
{
  is_sismos_ = (opt.sismos || !opt.receivers_file.empty()) && opt.sismos_save;
  sismo_folder_ = opt.sismo_folder;
  rcv_coords_.clear();

  if (opt.receivers_file.empty())
  {
    rcv_coords_.push_back({opt.rcvx, opt.rcvy, opt.rcvz});
  }
  else
  {
    std::ifstream f(opt.receivers_file);
    if (!f)
      throw std::runtime_error("Cannot open receivers file: " +
                               opt.receivers_file);
    std::string line;
    int lineNumber = 0;
    while (std::getline(f, line))
    {
      lineNumber++;
      const auto hash = line.find('#');
      if (hash != std::string::npos) line.erase(hash);
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream iss(line);
      float x, y, z;
      if (!(iss >> x))
        continue; 
      if (!(iss >> y >> z))
        throw std::runtime_error(opt.receivers_file + ":" +
                                 std::to_string(lineNumber) +
                                 ": expected 'x y z'");
      rcv_coords_.push_back({x, y, z});
    }
    if (rcv_coords_.empty())
      throw std::runtime_error("No receiver found in " + opt.receivers_file);
  }

  for (size_t r = 0; r < rcv_coords_.size(); r++)
  {
    const auto& c = rcv_coords_[r];
    if (c[0] < 0 || c[0] > opt.lx || c[1] < 0 || c[1] > opt.ly || c[2] < 0 ||
        c[2] > opt.lz)
      throw std::runtime_error("Receiver " + std::to_string(r) + " (" +
                               std::to_string(c[0]) + ", " +
                               std::to_string(c[1]) + ", " +
                               std::to_string(c[2]) + ") is outside the domain");
  }

  std::cout << rcv_coords_.size() << " receiver(s)"
            << (is_sismos_ ? ", sismograms will be saved in '" +
                                  sismo_folder_ + "'"
                            : ", sismograms not saved (use --sismos)")
            << std::endl;
}

void SEMproxy::saveSismos()
{
  const auto start = std::chrono::steady_clock::now();
  namespace fs = std::filesystem;
  fs::create_directories(sismo_folder_);

  const int nbReceivers = static_cast<int>(rcv_coords_.size());

#ifdef USE_KOKKOS
  Kokkos::fence();
#endif

  {
    std::ofstream f(sismo_folder_ + "/sismos.bin", std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write sismos.bin");
    std::vector<float> row(num_sample_);
    for (int r = 0; r < nbReceivers; r++)
    {
      for (int t = 0; t < num_sample_; t++) row[t] = pnAtReceiver(r, t);
      f.write(reinterpret_cast<const char*>(row.data()),
              row.size() * sizeof(float));
    }
  }

  {
    std::ofstream f(sismo_folder_ + "/sismos_meta.json");
    if (!f) throw std::runtime_error("Cannot write sismos_meta.json");
    f << "{\n"
      << "  \"dtype\": \"float32\",\n"
      << "  \"file\": \"sismos.bin\",\n"
      << "  \"shape\": [" << nbReceivers << ", " << num_sample_ << "],\n"
      << "  \"layout\": \"receiver-major: row r = sismogram of receiver r\",\n"
      << "  \"dt\": " << dt_ << ",\n"
      << "  \"receivers\": [";
    for (int r = 0; r < nbReceivers; r++)
    {
      f << (r ? ", " : "") << "[" << rcv_coords_[r][0] << ", "
        << rcv_coords_[r][1] << ", " << rcv_coords_[r][2] << "]";
    }
    f << "]\n}\n";
  }

  sismo_write_seconds_ +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
}

void SEMproxy::writeMetrics()
{
  if (metrics_file_.empty() && metrics_csv_.empty()) return;

  const double mega = 1e6;
  const double tSnap = snap_write_seconds_;
  const double tSismo = is_sismos_ ? sismo_write_seconds_ : 0.0;
  // t_io_s = file writes only, every output included
  const double tIo =
      tSnap + tSismo + slice_write_seconds_ + statistics_write_seconds_;
  // device -> host copies made before writing or analysing on the host
  const double tCopies = snap_host_copy_seconds_ + slice_host_copy_seconds_ +
                         statistics_host_copy_seconds_;
  // computations added to the simulation (insitu_copy_s_ is already counted
  // inside insitu_stats_s_)
  const double tInsitu = insitu_stats_s_ + insitu_pod_s_ + insitu_sismo_s_ +
                         insitu_argmax_s_ + insitu_maps_s_ + insitu_kmeans_s_ +
                         insitu_svd_s_;
  // insitu_sismo_s_ is measured inside the receivers loop, so it is already
  // part of t_receivers_s_: leave it out here to avoid counting it twice
  const double tAnalysis = slice_extract_seconds_ +
                           statistics_compute_seconds_ +
                           (tInsitu - insitu_sismo_s_) + t_speed_s_;
  // what no timer covers: progress prints, loop overhead, untimed diagnostics
  const double tOther =
      t_run_s_ - t_compute_s_ - t_receivers_s_ - tIo - tCopies - tAnalysis;
  const unsigned long long nodesBytes =
      is_snapshots_
          ? static_cast<unsigned long long>(m_mesh->getNumberOfNodes()) * 3 *
                sizeof(float)
          : 0ULL;
  const unsigned long long sismoBytes =
      is_sismos_ ? static_cast<unsigned long long>(rcv_coords_.size()) *
                       num_sample_ * sizeof(float)
                 : 0ULL;
  const unsigned long long totalBytes =
      snap_bytes_ + nodesBytes + sismoBytes + slice_bytes_;
  const unsigned long long statsBytes =
      is_statistics_ ? static_cast<unsigned long long>(m_mesh->getNumberOfNodes()) *
                           4 * sizeof(float)
                     : 0ULL;

  RunMetrics m;

  m.addStr("label", run_label_);
  char host[256] = "unknown";
  gethostname(host, sizeof(host) - 1);
  m.addStr("hostname", host);
  const char* jobId = std::getenv("SLURM_JOB_ID");
  m.addStr("slurm_job_id", jobId ? jobId : "");
#ifdef USE_KOKKOS
  m.addStr("backend", Kokkos::DefaultExecutionSpace::name());
  m.addInt("host_threads", Kokkos::DefaultHostExecutionSpace().concurrency());
#else
  m.addStr("backend", "std::vector");
  m.addInt("host_threads", 1);
#endif

  m.addStr("method", opt_method_);
  m.addStr("implem", opt_implem_);
  m.addStr("mesh", opt_mesh_);
  m.addInt("order", m_mesh->getOrder());
  m.addInt("ex", nb_elements_[0]);
  m.addInt("ey", nb_elements_[1]);
  m.addInt("ez", nb_elements_[2]);
  m.addInt("nodes", m_mesh->getNumberOfNodes());
  m.addInt("elements", m_mesh->getNumberOfElements());
  m.addNum("dt", dt_);
  m.addNum("timemax", timemax_);
  m.addInt("iterations", num_sample_);
  m.addInt("snapshots", is_snapshots_ ? 1 : 0);
  m.addInt("snap_interval", is_snapshots_ ? snap_time_interval_ : 0);
  m.addInt("sismos", is_sismos_ ? 1 : 0);
  m.addInt("receivers", static_cast<long long>(rcv_coords_.size()));

  m.addNum("speed_c_m_s", speed_c_);
  m.addNum("speed_t0_s", speed_t0_);
  m.addNum("speed_r2", speed_r2_);
  m.addNum("t_speed_s", t_speed_s_);

  m.addNum("t_init_s", t_init_s_);
  m.addNum("t_run_s", t_run_s_);
  m.addNum("t_total_s", t_init_s_ + t_run_s_);
  m.addNum("t_compute_s", t_compute_s_);
  m.addNum("t_compute_per_step_ms",
           num_sample_ > 0 ? 1e3 * t_compute_s_ / num_sample_ : 0.0);
  m.addNum("t_snapshots_s", tSnap);
  m.addNum("t_sismos_s", tSismo);
  m.addNum("t_receivers_s", t_receivers_s_);
  m.addNum("t_io_s", tIo);
  m.addNum("t_copies_s", tCopies);
  m.addNum("t_analysis_s", tAnalysis);
  m.addNum("t_other_s", tOther);
  m.addNum("io_fraction", t_run_s_ > 0 ? tIo / t_run_s_ : 0.0);

  m.addInt("snapshot_files", snap_count_);
  m.addInt("snapshot_bytes", static_cast<long long>(snap_bytes_));
  m.addInt("nodes_bytes", static_cast<long long>(nodesBytes));
  m.addInt("sismo_bytes", static_cast<long long>(sismoBytes));
  m.addInt("total_bytes", static_cast<long long>(totalBytes));
  m.addNum("snapshot_MBps", tSnap > 0 ? snap_bytes_ / mega / tSnap : 0.0);
  m.addNum("io_MBps",
           tIo > 0 ? (snap_bytes_ + sismoBytes + slice_bytes_ + statsBytes) /
                         mega / tIo
                   : 0.0);
  m.addNum("wave_speed_m_s", wave_speed);

  m.addInt("stats", is_statistics_ ? 1 : 0);
  m.addInt("stats_interval", is_statistics_ ? stats_interval_ : 0);
  m.addInt("stats_samples", statistics_samples_);
  m.addNum("t_stats_compute_s", statistics_compute_seconds_);
  m.addNum("t_stats_copy_s", statistics_host_copy_seconds_);
  m.addNum("t_stats_write_s", statistics_write_seconds_);
  m.addInt("stats_bytes", static_cast<long long>(statsBytes));
  m.addNum("t_snapshots_copy_s", snap_host_copy_seconds_);
  m.addInt("slices", is_slices_ ? 1 : 0);
  m.addInt("slice_interval", is_slices_ ? slice_interval_ : 0);
  m.addStr("slice_axis", is_slices_ ? std::string(1, "xyz"[slice_axis_]) : "");
  m.addNum("slice_coord_m", is_slices_ ? slice_coord_actual_ : 0.0);
  m.addInt("slice_nodes", slice_nodes_);
  m.addInt("slice_files", slice_count_);
  m.addInt("slice_bytes", static_cast<long long>(slice_bytes_));
  m.addNum("t_slices_extract_s", slice_extract_seconds_);
  m.addNum("t_slices_copy_s", slice_host_copy_seconds_);
  m.addNum("t_slices_write_s", slice_write_seconds_);
  m.addNum("t_slices_s", slice_extract_seconds_ + slice_host_copy_seconds_ +
                            slice_write_seconds_);
  m.addInt("slice_full_equiv_bytes",
           static_cast<long long>(slice_count_) * m_mesh->getNumberOfNodes() * static_cast<long long>(sizeof(float)));

  m.addInt("insitu_stats", insitu_stats_on_ ? 1 : 0);
  m.addInt("insitu_sismo_svd", insitu_svd_on_ ? 1 : 0);
  m.addInt("insitu_maps", insitu_maps_on_ ? 1 : 0);
  m.addInt("insitu_kmeans", insitu_kmeans_k_);
  m.addInt("insitu_var_compare", insitu_var_on_ ? 1 : 0);
  m.addStr("insitu_where", insitu_stats_on_ ? (insitu_on_gpu_ ? "gpu" : "host") : "");
  m.addInt("insitu_pod_rank", insitu_pod_rank_);
  m.addInt("insitu_interval", insitu_field_on_ ? insitu_interval_ : 0);
  m.addInt("insitu_calls", insitu_calls_);
  m.addNum("t_insitu_stats_s", insitu_stats_s_);
  m.addNum("t_insitu_copy_s", insitu_copy_s_);
  m.addNum("t_insitu_pod_s", insitu_pod_s_);
  m.addNum("t_insitu_sismo_s", insitu_sismo_s_);
  m.addNum("t_insitu_argmax_s", insitu_argmax_s_);
  m.addNum("t_insitu_maps_s", insitu_maps_s_);
  m.addNum("t_insitu_kmeans_s", insitu_kmeans_s_);
  m.addNum("t_insitu_svd_s", insitu_svd_s_);
  m.addNum("t_insitu_total_s", tInsitu);
  m.addInt("insitu_bus_field_bytes", static_cast<long long>(insitu_copy_bytes_));
  m.addInt("insitu_bus_result_bytes", static_cast<long long>(insitu_result_bytes_));
  m.addInt("insitu_pod_basis_bytes",
           static_cast<long long>(m_mesh->getNumberOfNodes()) *
               (insitu_pod_rank_ > 0 ? insitu_pod_rank_ + 1 : 0) *
               static_cast<long long>(sizeof(float)));

  m.addNum("peak_rss_MiB", peakRssMiB());

  try
  {
    if (!metrics_file_.empty())
    {
      m.writeJson(metrics_file_);
      std::cout << "Metrics written to " << metrics_file_ << std::endl;
    }
    if (!metrics_csv_.empty())
    {
      m.appendCsv(metrics_csv_);
      std::cout << "Metrics appended to " << metrics_csv_ << std::endl;
    }
  }
  catch (const std::exception& e)
  {
    std::cerr << "WARNING: metrics not written: " << e.what() << std::endl;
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
  float sqrtDim3 = 1.73;  
  float min_spacing = m_mesh->getMinSpacing();
  float v_max = m_mesh->getMaxSpeed();

  float dt = cfl_factor * min_spacing / (sqrtDim3 * v_max);

  return dt;
}

void SEMproxy::initInsitu(const SemProxyOptions& opt)
{
  insitu_stats_on_ = opt.insitu_stats;
  insitu_on_gpu_ = (opt.insitu_where == "gpu");
  insitu_folder_ = opt.insitu_folder;
  insitu_modes_ = opt.insitu_modes;
  insitu_pod_rank_ = opt.insitu_pod_rank;
  insitu_var_on_ = opt.insitu_var_compare;
  insitu_svd_on_ = opt.insitu_sismo_svd && !rcv_coords_.empty();
  insitu_kmeans_k_ = opt.insitu_kmeans;
  insitu_maps_on_ = opt.insitu_maps || opt.insitu_kmeans > 0;
  insitu_arrival_rel_ = opt.insitu_arrival_rel;
  if (insitu_svd_on_)
  {
    if (rcv_coords_.size() > 256)
      throw std::runtime_error("--insitu-sismo-svd: at most 256 receivers");
    insitu_gram_ = std::make_unique<insitu::SismoGram>(static_cast<int>(rcv_coords_.size()));
  }
#ifdef USE_KOKKOS
  if (insitu_maps_on_)
    insitu_maps_ = std::make_unique<insitu::NodeMaps>(m_mesh->getNumberOfNodes(), insitu_arrival_rel_);
#else
  if (insitu_maps_on_) throw std::runtime_error("--insitu-maps/--insitu-kmeans need a Kokkos build");
#endif
  insitu_field_on_ = insitu_stats_on_ || opt.insitu_pod_rank > 0 || insitu_var_on_ || insitu_maps_on_;
  insitu_any_ = insitu_field_on_ || insitu_svd_on_;
  insitu_var_offsets_.clear();
  {
    std::stringstream ss(opt.insitu_var_offsets);
    std::string tok;
    while (std::getline(ss, tok, ',')) insitu_var_offsets_.push_back(std::stod(tok));
    if (insitu_var_offsets_.empty()) insitu_var_offsets_.push_back(0.0);
  }
  insitu_interval_ =
      opt.insitu_interval > 0 ? opt.insitu_interval : opt.snap_interval;
  if (insitu_interval_ <= 0) insitu_interval_ = 10;
  if (insitu_stats_on_) insitu_sismo_.assign(rcv_coords_.size(), {});
#ifdef USE_KOKKOS
  if (opt.insitu_pod_rank > 0)
    insitu_pod_ = std::make_unique<insitu::StreamingPOD>(
        m_mesh->getNumberOfNodes(), opt.insitu_pod_rank);
#else
  if (opt.insitu_pod_rank > 0)
    throw std::runtime_error("--insitu-pod-rank needs a Kokkos build");
  if (opt.insitu_stats && insitu_on_gpu_)
    throw std::runtime_error("--insitu-where gpu needs a Kokkos build");
#endif
  if (insitu_any_)
  {
    std::filesystem::create_directories(insitu_folder_);
    std::cout << "In-situ: every " << insitu_interval_ << " iterations, stats "
              << (insitu_stats_on_ ? (insitu_on_gpu_ ? "on GPU" : "on host")
                                   : "off")
              << ", POD rank " << opt.insitu_pod_rank << " -> "
              << insitu_folder_ << std::endl;
  }
}

void SEMproxy::insituField(int indexTimeSample)
{
  using clock = std::chrono::steady_clock;
  const int nbNodes = m_mesh->getNumberOfNodes();
  insitu_calls_++;

  if (insitu_stats_on_)
  {
    const auto t0 = clock::now();
    insitu::Moments m;
    if (insitu_on_gpu_)
    {
#ifdef USE_KOKKOS
      m = insitu::momentsOnDevice(pnGlobal, i1, nbNodes);
      insitu_result_bytes_ += sizeof(insitu::Moments);
#endif
    }
    else
    {
      const auto c0 = clock::now();
#ifdef USE_KOKKOS
      Kokkos::fence();
#endif
      insitu_host_buf_.resize(nbNodes);
      for (int n = 0; n < nbNodes; n++) insitu_host_buf_[n] = pnGlobal(n, i1);
      insitu_copy_s_ += std::chrono::duration<double>(clock::now() - c0).count();
      insitu_copy_bytes_ += static_cast<unsigned long long>(nbNodes) * sizeof(float);
      m = insitu::momentsOnHost(insitu_host_buf_);
    }
    insitu_rows_.push_back({indexTimeSample, m});
    insitu_stats_s_ += std::chrono::duration<double>(clock::now() - t0).count();
  }

  if (insitu_maps_on_)
  {
    const auto t0 = clock::now();
    insitu::ArgMaxAbs am;
#ifdef USE_KOKKOS
    am = insitu::argMaxAbsOnDevice(pnGlobal, i1, nbNodes);
    insitu_result_bytes_ += sizeof(insitu::ArgMaxAbs);
#else
    for (int n = 0; n < nbNodes; n++)
    {
      const double a = std::fabs(static_cast<double>(pnGlobal(n, i1)));
      if (a > am.v) { am.v = a; am.i = n; }
    }
#endif
    insitu_argmax_s_ += std::chrono::duration<double>(clock::now() - t0).count();
    insitu_global_max_ = std::max(insitu_global_max_, am.v);
    insitu_last_it_ = indexTimeSample;
#ifdef USE_KOKKOS
    if (insitu_maps_on_)
    {
      const auto t2 = clock::now();
      insitu_maps_->update(pnGlobal, i1, indexTimeSample, insitu_global_max_);
      insitu_maps_s_ += std::chrono::duration<double>(clock::now() - t2).count();
    }
#endif
  }

  if (insitu_var_on_)
  {
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point a) {
      return std::chrono::duration<double>(clk::now() - a).count();
    };
    auto c0 = clk::now();
#ifdef USE_KOKKOS
    Kokkos::fence();
#endif
    insitu_host_buf_.resize(nbNodes);
    for (int n = 0; n < nbNodes; n++) insitu_host_buf_[n] = pnGlobal(n, i1);
    const double tCopy = secs(c0);
    for (double off : insitu_var_offsets_)
    {
      VarRow row{indexTimeSample, off, 0, 0, 0, 0, 0, 0, 0, 0, tCopy, 0};
      auto t = clk::now();
      row.ref = insitu::varianceReference(insitu_host_buf_, off);
      row.t_ref = secs(t);
      t = clk::now();
      row.welford = insitu::varianceWelfordSequential(insitu_host_buf_, off);
      row.t_welford = secs(t);
#ifdef USE_KOKKOS
      t = clk::now();
      row.naive = insitu::varianceNaiveOnDevice(pnGlobal, i1, nbNodes, off);
      row.t_naive = secs(t);
      t = clk::now();
      row.chan =
          insitu::varianceWelfordChanOnDevice(pnGlobal, i1, nbNodes, off);
      row.t_chan = secs(t);
      t = clk::now();  
      insitu::momentsOnDevice(pnGlobal, i1, nbNodes, off);
      row.t_moments = secs(t);
#endif
      insitu_var_rows_.push_back(row);
    }
  }

#ifdef USE_KOKKOS
  if (insitu_pod_)
  {
    const auto t0 = clock::now();
    insitu_pod_->update(pnGlobal, i1);
    insitu_pod_s_ += std::chrono::duration<double>(clock::now() - t0).count();
  }
#endif
}

void SEMproxy::finishInsitu()
{
  if (!insitu_any_) return;
  const std::string cols = insitu::statsCsvColumns();

  if (insitu_stats_on_)
  {
    std::ofstream f(insitu_folder_ + "/insitu_snapshot_stats.csv");
    if (!f) throw std::runtime_error("Cannot write insitu_snapshot_stats.csv");
    f.precision(9);
    f << "iteration,time_s," << cols << "\n";
    for (const auto& row : insitu_rows_)
    {
      f << row.iteration << "," << row.iteration * dt_ << ",";
      insitu::writeStatsRow(f, row.m);
      f << "\n";
    }

    std::ofstream g(insitu_folder_ + "/insitu_sismo_stats.csv");
    if (!g) throw std::runtime_error("Cannot write insitu_sismo_stats.csv");
    g.precision(9);
    g << "receiver,x,y,z,distance," << cols << ",peak_abs,t_peak,energy_dt\n";
    for (size_t r = 0; r < insitu_sismo_.size(); r++)
    {
      const auto& c = rcv_coords_[r];
      const double d = std::sqrt(std::pow(c[0] - src_coord_[0], 2) +
                                 std::pow(c[1] - src_coord_[1], 2) +
                                 std::pow(c[2] - src_coord_[2], 2));
      const auto& a = insitu_sismo_[r];
      g << r << "," << c[0] << "," << c[1] << "," << c[2] << "," << d << ",";
      insitu::writeStatsRow(g, a.m);
      g << "," << a.m.max_abs << "," << a.t_peak << "," << a.m.energy * dt_
        << "\n";
    }
  }

  if (insitu_var_on_)
  {
    std::ofstream f(insitu_folder_ + "/insitu_variance_compare.csv");
    if (!f) throw std::runtime_error("Cannot write insitu_variance_compare.csv");
    f.precision(12);
    f << "iteration,offset,var_ref,var_naive,var_welford,var_welford_chan,"
         "relerr_naive,relerr_welford,relerr_welford_chan,t_naive_s,"
         "t_welford_seq_s,t_welford_chan_s,t_moments_full_s,t_copy_s,t_ref_s\n";
    auto rel = [](double v, double ref) {
      return ref != 0.0 ? std::fabs(v - ref) / std::fabs(ref) : std::fabs(v);
    };
    for (const auto& r : insitu_var_rows_)
      f << r.iteration << "," << r.offset << "," << r.ref << "," << r.naive
        << "," << r.welford << "," << r.chan << "," << rel(r.naive, r.ref)
        << "," << rel(r.welford, r.ref) << "," << rel(r.chan, r.ref) << ","
        << r.t_naive << "," << r.t_welford << "," << r.t_chan << ","
        << r.t_moments << "," << r.t_copy << "," << r.t_ref << "\n";
  }

#ifdef USE_KOKKOS
  if (insitu_pod_)
  {
    const std::string modes = insitu_modes_ ? "insitu_pod_modes.bin" : "";
    insitu_pod_->writeJson(insitu_folder_ + "/insitu_pod.json", insitu_interval_,
                           dt_, modes);
    if (insitu_modes_) insitu_pod_->writeModes(insitu_folder_ + "/" + modes);
  }
#endif

  if (insitu_svd_on_)
  {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<double> sv = insitu_gram_->singularValues();
    double tot = 0.0;
    for (double v : sv) tot += v * v;
    int k99 = 0;
    double acc = 0.0;
    while (k99 < static_cast<int>(sv.size()) && acc < 0.99 * tot) { acc += sv[k99] * sv[k99]; k99++; }
    std::ofstream f(insitu_folder_ + "/insitu_sismo_svd.json");
    if (!f) throw std::runtime_error("Cannot write insitu_sismo_svd.json");
    f.precision(12);
    f << "{\n  \"n_receivers\": " << sv.size() << ",\n  \"svd_k99\": " << k99 << ",\n  \"singular_values\": [";
    for (size_t i = 0; i < sv.size(); i++) f << (i ? ", " : "") << sv[i];
    f << "]\n}\n";
    insitu_svd_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

#ifdef USE_KOKKOS
  if (insitu_maps_on_)
  {
    const int N = m_mesh->getNumberOfNodes();
    insitu::writeMap(insitu_folder_ + "/insitu_map_maxabs.bin", insitu_maps_->maxAbs, N);
    insitu::writeMap(insitu_folder_ + "/insitu_map_tfirst.bin", insitu_maps_->tFirst, N);
    insitu::writeMap(insitu_folder_ + "/insitu_map_tpeak.bin", insitu_maps_->tPeak, N);
    if (insitu_kmeans_k_ > 0)
    {
      const auto t0 = std::chrono::steady_clock::now();
      insitu::KMeansMaps km;
      km.fit(*insitu_maps_, insitu_kmeans_k_, static_cast<double>(dt_));
      km.write(insitu_folder_);
      insitu_kmeans_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
  }
#endif

  std::cout << "---- In-situ        : " << insitu_calls_ << " analyses, stats "
            << insitu_stats_s_ << " s, POD " << insitu_pod_s_ << " s, sismos "
            << insitu_sismo_s_ << " s, field bytes on bus " << insitu_copy_bytes_
            << ", results on bus " << insitu_result_bytes_ << " -> "
            << insitu_folder_ << std::endl;
}

void SEMproxy::initSnapshots(const SemProxyOptions& opt)
{
  is_snapshots_ = opt.snapshots;
  snap_time_interval_ = opt.snap_interval;
  snap_folder_ = opt.snap_folder;
  if (!is_snapshots_) return;

  namespace fs = std::filesystem;
  fs::create_directories(snap_folder_);

  const int nbNodes = m_mesh->getNumberOfNodes();
  snap_buffer_.resize(nbNodes);

  {
    std::vector<float> coords(static_cast<size_t>(nbNodes) * 3);
    for (int n = 0; n < nbNodes; n++)
      for (int d = 0; d < 3; d++)
        coords[static_cast<size_t>(n) * 3 + d] = m_mesh->nodeCoord(n, d);

    std::ofstream f(snap_folder_ + "/nodes.bin", std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write " + snap_folder_ + "/nodes.bin");
    f.write(reinterpret_cast<const char*>(coords.data()),
            coords.size() * sizeof(float));
  }

  {
    std::ofstream f(snap_folder_ + "/snapshots_meta.json");
    if (!f) throw std::runtime_error("Cannot write snapshots_meta.json");
    f << "{\n"
      << "  \"dtype\": \"float32\",\n"
      << "  \"nodes_file\": \"nodes.bin\",\n"
      << "  \"nodes_shape\": [" << nbNodes << ", 3],\n"
      << "  \"snapshot_pattern\": \"snapshot_<iteration:05d>.bin\",\n"
      << "  \"snapshot_shape\": [" << nbNodes << "],\n"
      << "  \"snap_interval\": " << snap_time_interval_ << ",\n"
      << "  \"dt\": " << dt_ << ",\n"
      << "  \"num_iterations\": " << num_sample_ << ",\n"
      << "  \"order\": " << m_mesh->getOrder() << ",\n"
      << "  \"ex\": " << nb_elements_[0] << ", \"ey\": " << nb_elements_[1]
      << ", \"ez\": " << nb_elements_[2] << ",\n"
      << "  \"lx\": " << domain_size_[0] << ", \"ly\": " << domain_size_[1]
      << ", \"lz\": " << domain_size_[2] << "\n"
      << "}\n";
  }

  std::cout << "Snapshots enabled: every " << snap_time_interval_
            << " iterations in folder '" << snap_folder_ << "'" << std::endl;
}

void SEMproxy::saveSnapshot(int indexTimeSample)
{
#ifdef USE_KOKKOS
  Kokkos::fence(); 
#endif

  const int nbNodes = m_mesh->getNumberOfNodes();
  const auto copyStart = std::chrono::steady_clock::now();
  for (int n = 0; n < nbNodes; n++) snap_buffer_[n] = pnGlobal(n, i1);
  snap_host_copy_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - copyStart).count();

  std::ostringstream filename;
  filename << snap_folder_ << "/snapshot_" << std::setfill('0') << std::setw(5)
           << indexTimeSample << ".bin";

  const auto writeStart = std::chrono::steady_clock::now();
  std::ofstream f(filename.str(), std::ios::binary);
  if (!f) throw std::runtime_error("Cannot write " + filename.str());
  f.write(reinterpret_cast<const char*>(snap_buffer_.data()),
          snap_buffer_.size() * sizeof(float));
  f.close();

  snap_count_++;
  snap_bytes_ += snap_buffer_.size() * sizeof(float);
    snap_write_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - writeStart).count();
}

template <class Field>
void SEMproxy::saveField(const Field& field, const std::string& filename,
                         const std::string& label, float divisor)
{
#ifdef USE_KOKKOS
  Kokkos::fence();
#endif

  const int nbNodes = m_mesh->getNumberOfNodes();
  std::vector<float> buffer(nbNodes);
  const auto copyStart = std::chrono::steady_clock::now();
  for (int n = 0; n < nbNodes; n++)
  {
    buffer[n] = static_cast<float>(field(n, 0) / divisor);
  }
  statistics_host_copy_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - copyStart).count();

  const auto writeStart = std::chrono::steady_clock::now();
  std::ofstream f(filename, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot write " + filename);
  f.write(reinterpret_cast<const char*>(buffer.data()),
          buffer.size() * sizeof(float));
  f.close();
  statistics_write_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - writeStart).count();

  std::cout << "---- " << label << " Field : 1 file, "
            << buffer.size() * sizeof(float) << " bytes." << std::endl;
}

void SEMproxy::initSlices(const SemProxyOptions& opt)
{
  is_slices_ = opt.slice;
  if (!is_slices_) return;

  slice_folder_ = opt.slice_folder;
  slice_interval_ =
      opt.slice_interval > 0 ? opt.slice_interval : opt.snap_interval;
  if (slice_interval_ <= 0) slice_interval_ = 10;
  slice_axis_ = opt.slice_axis == "x" ? 0 : (opt.slice_axis == "y" ? 1 : 2);
  const double requested = opt.slice_coord >= 0.f
                               ? static_cast<double>(opt.slice_coord)
                               : 0.5 * domain_size_[slice_axis_];

  const int nbNodes = m_mesh->getNumberOfNodes();
  auto rounded = [&](int n) {
    return std::round(static_cast<double>(m_mesh->nodeCoord(n, slice_axis_)) *
                      1000.0) /
           1000.0;
  };

  double best = 0.0, bestDist = 1e300;
  for (int n = 0; n < nbNodes; n++)
  {
    const double c = rounded(n);
    const double d = std::fabs(c - requested);
    if (d < bestDist || (d == bestDist && c < best))
    {
      bestDist = d;
      best = c;
    }
  }
  slice_coord_actual_ = static_cast<float>(best);

  std::vector<int> idx;
  for (int n = 0; n < nbNodes; n++)
    if (rounded(n) == best) idx.push_back(n);
  slice_nodes_ = static_cast<int>(idx.size());

  slice_idx_ = allocateVector<vectorInt>(slice_nodes_, "slice_idx");
  slice_buf_ = allocateArray2D<arrayReal>(slice_nodes_, 1, "slice_buf");
  slice_host_.resize(slice_nodes_);
  for (int k = 0; k < slice_nodes_; k++) slice_idx_(k) = idx[k];

  namespace fs = std::filesystem;
  fs::create_directories(slice_folder_);

  {  
    std::ofstream f(slice_folder_ + "/slice_indices.bin", std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write slice_indices.bin");
    f.write(reinterpret_cast<const char*>(idx.data()),
            idx.size() * sizeof(int));
  }
  {
    std::vector<float> coords(static_cast<size_t>(slice_nodes_) * 3);
    for (int k = 0; k < slice_nodes_; k++)
      for (int d = 0; d < 3; d++)
        coords[static_cast<size_t>(k) * 3 + d] = m_mesh->nodeCoord(idx[k], d);
    std::ofstream f(slice_folder_ + "/slice_coords.bin", std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write slice_coords.bin");
    f.write(reinterpret_cast<const char*>(coords.data()),
            coords.size() * sizeof(float));
  }
  {
    std::ofstream f(slice_folder_ + "/slice_meta.json");
    if (!f) throw std::runtime_error("Cannot write slice_meta.json");
    f << "{\n"
      << "  \"dtype\": \"float32\",\n"
      << "  \"axis\": \"" << "xyz"[slice_axis_] << "\",\n"
      << "  \"coord_requested\": " << requested << ",\n"
      << "  \"coord_actual\": " << slice_coord_actual_ << ",\n"
      << "  \"slice_nodes\": " << slice_nodes_ << ",\n"
      << "  \"snapshot_nodes\": " << nbNodes << ",\n"
      << "  \"indices_file\": \"slice_indices.bin\",\n"
      << "  \"coords_file\": \"slice_coords.bin\",\n"
      << "  \"slice_pattern\": \"slice_<iteration:05d>.bin\",\n"
      << "  \"slice_interval\": " << slice_interval_ << ",\n"
      << "  \"dt\": " << dt_ << ",\n"
      << "  \"num_iterations\": " << num_sample_ << ",\n"
      << "  \"order\": " << m_mesh->getOrder() << ",\n"
      << "  \"ex\": " << nb_elements_[0] << ", \"ey\": " << nb_elements_[1]
      << ", \"ez\": " << nb_elements_[2] << ",\n"
      << "  \"lx\": " << domain_size_[0] << ", \"ly\": " << domain_size_[1]
      << ", \"lz\": " << domain_size_[2] << "\n"
      << "}\n";
  }

  std::cout << "Slices enabled: plane " << "xyz"[slice_axis_] << " = "
            << slice_coord_actual_ << " m (requested " << requested << " m), "
            << slice_nodes_ << " nodes, every " << slice_interval_
            << " iterations in folder '" << slice_folder_ << "'" << std::endl;
}

void SEMproxy::saveSlice(int indexTimeSample)
{
  using clock = std::chrono::steady_clock;
  const auto extractStart = clock::now();
#ifdef USE_KOKKOS
  {
    const auto idx = slice_idx_;
    const auto buf = slice_buf_;
    const auto pn = pnGlobal;
    const int col = i1;
    Kokkos::parallel_for("slice_gather", slice_nodes_,
                         KOKKOS_LAMBDA(const int k) {
                           buf(k, 0) = pn(idx(k), col);
                         });
    Kokkos::fence();
  }
#else
  for (int k = 0; k < slice_nodes_; k++)
    slice_buf_(k, 0) = pnGlobal(slice_idx_(k), i1);
#endif
  slice_extract_seconds_ +=
      std::chrono::duration<double>(clock::now() - extractStart).count();

  const auto copyStart = clock::now();
  for (int k = 0; k < slice_nodes_; k++) slice_host_[k] = slice_buf_(k, 0);
  slice_host_copy_seconds_ +=
      std::chrono::duration<double>(clock::now() - copyStart).count();

  std::ostringstream filename;
  filename << slice_folder_ << "/slice_" << std::setfill('0') << std::setw(5)
           << indexTimeSample << ".bin";

  const auto writeStart = clock::now();
  std::ofstream f(filename.str(), std::ios::binary);
  if (!f) throw std::runtime_error("Cannot write " + filename.str());
  f.write(reinterpret_cast<const char*>(slice_host_.data()),
          slice_host_.size() * sizeof(float));
  f.close();
  slice_write_seconds_ +=
      std::chrono::duration<double>(clock::now() - writeStart).count();

  slice_count_++;
  slice_bytes_ += slice_host_.size() * sizeof(float);
}

void SEMproxy::initPpm(const SemProxyOptions& opt) {
  ppm_ = opt.ppm;
  if (!ppm_) return;
  ppm_interval_ = opt.ppm_interval > 0 ? opt.ppm_interval : 10;
  ppm_format_ = opt.ppm_format;
  ppm_width_ = opt.ppm_width;
  ppm_height_ = std::max(1L, std::lround(ppm_width_ * domain_size_[1] / domain_size_[0]));
  ppm_folder_ = opt.ppm_folder;
  ppm_nodes_.assign(ppm_width_ * ppm_height_, -1);
  std::filesystem::create_directories(ppm_folder_);

  const int nbNodes = m_mesh->getNumberOfNodes();
  const double target = 0.5 * domain_size_[2];
  double best = 0.0, bestDist = 1e300;
  for (int n = 0; n < nbNodes; n++) {
    const double z = std::round(m_mesh->nodeCoord(n, 2) * 1000.0) / 1000.0;
    const double d = std::fabs(z - target);
    if (d < bestDist) { bestDist = d; best = z; }
  }

  const int W = ppm_width_;
  const int H = ppm_height_;
  for (int n = 0; n < nbNodes; n++) {
    const double z = std::round(m_mesh->nodeCoord(n, 2) * 1000.0) / 1000.0;
    if (z != best) continue;
    const float x = m_mesh->nodeCoord(n, 0);
    const float y = m_mesh->nodeCoord(n, 1);
    const int i = std::lround(x / domain_size_[0] * (W - 1));
    const int j = std::lround(y / domain_size_[1] * (H - 1));
    if (i < 0 || i >= W || j < 0 || j >= H) continue;
    ppm_nodes_[(H - 1 - j) * W + i] = n;
  }
  std::cout << "PPM enabled: " << W << "x" << H << " every " << ppm_interval_
            << " iterations, plane z = " << best << " -> " << ppm_folder_ << std::endl;
}

void SEMproxy::savePPM(int indexTimeSample) {
#ifdef USE_KOKKOS
  Kokkos::fence();
#endif
  const int W = ppm_width_;
  const int H = ppm_height_;

  float vmax = 0.0f;
  for (int p = 0; p < W * H; p++) {
    const int n = ppm_nodes_[p];
    if (n >= 0) vmax = std::max(vmax, std::fabs(static_cast<float>(pnGlobal(n, i1))));
  }
  if (vmax == 0.0f) vmax = 1.0f;

  std::vector<unsigned char> img(static_cast<size_t>(W) * H * 3, 0);
  for (int p = 0; p < W * H; p++) {
    const int n = ppm_nodes_[p];
    int r = 0, g = 0, b = 0;
    if (n >= 0) colorMap(pnGlobal(n, i1) / vmax, r, g, b);
    img[3 * p] = r; img[3 * p + 1] = g; img[3 * p + 2] = b;
  }

  char name[256];
  std::snprintf(name, sizeof(name), "%s/ppm_%05d.ppm", ppm_folder_.c_str(), indexTimeSample);
  if (ppm_format_ == "P3") {
    std::ofstream f(name);
    f << "P3\n" << W << " " << H << "\n255\n";
    for (int p = 0; p < W * H; p++)
      f << int(img[3 * p]) << " " << int(img[3 * p + 1]) << " " << int(img[3 * p + 2]) << "\n";
  } else {
    std::ofstream f(name, std::ios::binary);
    f << "P6\n" << W << " " << H << "\n255\n";
    f.write(reinterpret_cast<const char*>(img.data()), img.size());
  }
}

void SEMproxy::colorMap(float v, int& r, int& g, int& b) {
  if (v < -1) v = -1;
  if (v > 1) v = 1;
  if (v < 0) {
    const int c = std::lround(255 * (1 + v));
    r = c; g = c; b = 255;
  } else {
    const int c = std::lround(255 * (1 - v));
    r = 255; g = c; b = c;
  }
}