#include "sem_proxy.h"

#include <cartesian_struct_builder.h>
#include <cartesian_unstruct_builder.h>
#include <sem_solver_acoustic.h>
#include <source_and_receiver_utils.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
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
  opt_implem_ = opt.implem;
  opt_method_ = opt.method;
  opt_mesh_ = opt.mesh;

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
  num_sample_ = timemax_ / dt_;

  m_solver = SolverFactory::createSolver(methodType, implemType, meshType,
                                         modelLocation, physicType, order);
  m_solver->computeFEInit(*m_mesh, sponge_size, opt.surface_sponge,
                          opt.taper_delta);

  initFiniteElem();

  initSnapshots(opt);
  initSlices(opt);
  initInsitu(opt);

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

  // to compute speed
  bool rcv0_hit = false;
  bool rcv1_hit = false;
  int arrival_iter_0 = -1;
  int arrival_iter_1 = -1;
  const float eps = 0.001f;

  for (int indexTimeSample = 0; indexTimeSample < num_sample_;
       indexTimeSample++)
  {
    startComputeTime = std::chrono::steady_clock::now();
    m_solver->computeOneStep(dt_, indexTimeSample, solverData);
#ifdef USE_KOKKOS
    Kokkos::fence();  // kernels are asynchronous: wait, so that the compute
                      // time is not charged to the next output
#endif

    if (is_statistics_ && indexTimeSample % stats_interval_ == 0) {
      const auto statisticsStart = std::chrono::steady_clock::now();
      const float median_step = 0.5f;
      // The first accumulated field initialises max and min (the views start
      // at 0, which would clip every node to max >= 0 and min <= 0).
      const bool first = (statistics_samples_ == 0);
      statistics_samples_++;
      const int nbStatNodes = m_mesh->getNumberOfNodes();
      #ifdef USE_KOKKOS
        // Local (shallow) copies of the views: a KOKKOS_LAMBDA must not
        // capture `this`, or it dereferences host members on the device.
        const auto pn = pnGlobal;
        const auto maxs = pnMaxs;
        const auto mins = pnMins;
        const auto means = pnMeans;
        const auto medians = pnMedians;
        const int col = i1;
        Kokkos::parallel_for("pressure_statistics", nbStatNodes,
                             KOKKOS_LAMBDA (const int i) {
          const float current = pn(i, col);
          if (first || current > maxs(i, 0)) {
            maxs(i, 0) = current;
          }
          if (first || current < mins(i, 0)) {
            mins(i, 0) = current;
          }
          means(i, 0) += current;  // divided by the sample count when saved
          if (current > medians(i, 0)) {
            medians(i, 0) += median_step;
          } else if (current < medians(i, 0)) {
            medians(i, 0) -= median_step;
          }
        });
        Kokkos::fence();
      #else
        for (int i = 0; i < nbStatNodes; i++) {
          const float current = pnGlobal(i, i1);
          if (first || current > pnMaxs(i, 0)) {
            pnMaxs(i, 0) = current;
          }
          if (first || current < pnMins(i, 0)) {
            pnMins(i, 0) = current;
          }
          pnMeans(i, 0) += current;  // divided by the sample count when saved
          if (current > pnMedians(i, 0)) {
            pnMedians(i, 0) += median_step;
          } else if (current < pnMedians(i, 0)) {
            pnMedians(i, 0) -= median_step;
          }
        }
      #endif
      statistics_compute_seconds_ += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - statisticsStart).count();
    }


    totalComputeTime += std::chrono::steady_clock::now() - startComputeTime;
    t_compute_s_ += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - startComputeTime)
                        .count();

    startOutputTime = std::chrono::steady_clock::now();

    if (indexTimeSample % 50 == 0)
    {
      m_solver->outputSolutionValues(indexTimeSample, i1, rhsElement[0],
                                     pnGlobal, "pnGlobal");
    }

    if (is_snapshots_ && indexTimeSample % snap_time_interval_ == 0)
    {
      saveSnapshot(indexTimeSample);
    }

    if (is_slices_ && indexTimeSample % slice_interval_ == 0)
    {
      saveSlice(indexTimeSample);
    }

    // In-situ analyses of the newest field (column i1), no file involved.
    if (insitu_field_on_ &&
        indexTimeSample % insitu_interval_ == 0)
    {
      insituField(indexTimeSample);
    }

    // Save pressure at receiver
    const int order = m_mesh->getOrder();

    const auto startReceivers = std::chrono::steady_clock::now();
    for (int r = 0; r < static_cast<int>(rcv_coords_.size()); r++)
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
                pnGlobal(nodeIdx, i2) * rhsWeightsRcv(r, globalNodeOnElement);
          }
        }
      }

      pnAtReceiver(r, indexTimeSample) = varnp1;
      if (insitu_stats_on_)
      {
        const auto t0 = std::chrono::steady_clock::now();
        insitu_sismo_[r].add(varnp1, indexTimeSample * dt_);
        insitu_sismo_s_ += std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
      }
    }
    t_receivers_s_ += std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - startReceivers)
                          .count();

    // In situ wave propagation speed calculation
    if (rcv_coords_.size() >= 2) 
    {
        // Detect when the pressure exceeds the threshold for receiver 0
        if (!rcv0_hit && pnAtReceiver(0, indexTimeSample) > eps) 
        {
            rcv0_hit = true;
            arrival_iter_0 = indexTimeSample;
        }
        
        // Detect when the pressure exceeds the threshold for receiver 1
        if (!rcv1_hit && pnAtReceiver(1, indexTimeSample) > eps) 
        {
            rcv1_hit = true;
            arrival_iter_1 = indexTimeSample;
        }
        
        // As soon as both receivers are hit, calculate and print the speed once
        if (rcv0_hit && rcv1_hit && wave_speed < 0.0f) 
        {
            // Distance from source to receiver 0
            float d0 = std::sqrt(std::pow(rcv_coords_[0][0] - src_coord_[0], 2) +
                                 std::pow(rcv_coords_[0][1] - src_coord_[1], 2) +
                                 std::pow(rcv_coords_[0][2] - src_coord_[2], 2));
            
            // Distance from source to receiver 1
            float d1 = std::sqrt(std::pow(rcv_coords_[1][0] - src_coord_[0], 2) +
                                 std::pow(rcv_coords_[1][1] - src_coord_[1], 2) +
                                 std::pow(rcv_coords_[1][2] - src_coord_[2], 2));
            
            float d = std::abs(d0 - d1);
            float delta_t = std::abs(arrival_iter_0 - arrival_iter_1) * dt_;
            
            if (delta_t > 0.0f) 
            {
                wave_speed = d / delta_t;
                std::cout << "\n[In situ] Wave speed detected at iteration " << indexTimeSample << ":" << std::endl;
                std::cout << "  -> Arrival Rcv0: " << arrival_iter_0 
                          << " | Arrival Rcv1: " << arrival_iter_1 << std::endl;
                std::cout << "  -> Propagation speed: " << wave_speed << " m/s\n" << std::endl;
            }
        }
    }
    if (insitu_svd_on_)
    {
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<double> col(rcv_coords_.size());
      for (size_t r = 0; r < col.size(); r++) col[r] = pnAtReceiver(r, indexTimeSample);
      insitu_gram_->add(col);
      insitu_svd_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    swap(i1, i2);
    auto tmp = solverData.m_i1;
    solverData.m_i1 = solverData.m_i2;
    solverData.m_i2 = tmp;

    totalOutputTime += std::chrono::steady_clock::now() - startOutputTime;
  }

  if (is_sismos_) saveSismos();
  finishInsitu();

  printf("Wave-speed : %f\n", wave_speed);
  if (is_statistics_)
  {
    saveMaxField();
    saveMinField();
    saveMeanField();
    saveMedianField();
  }

  t_run_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           runStart)
                 .count();

  float kerneltime_ms = time_point_cast<microseconds>(totalComputeTime)
                            .time_since_epoch()
                            .count();
  float outputtime_ms =
      time_point_cast<microseconds>(totalOutputTime).time_since_epoch().count();

  cout << "------------------------------------------------ " << endl;
  cout << "\n---- Elapsed Kernel Time : " << kerneltime_ms / 1E6 << " seconds."
       << endl;
  cout << "---- Elapsed Output Time : " << outputtime_ms / 1E6 << " seconds."
       << endl;
  if (is_sismos_)
  {
    cout << "---- Sismograms         : " << rcv_coords_.size()
         << " receivers, " << rcv_coords_.size() * num_sample_ * sizeof(float)
         << " bytes, " << sismo_write_seconds_ << " seconds." << endl;
  }
  if (is_slices_)
  {
    cout << "---- Slices              : " << slice_count_ << " files, "
         << slice_bytes_ << " bytes (" << slice_nodes_ << " nodes each), "
         << slice_extract_seconds_ << " s extract, "
         << slice_host_copy_seconds_ << " s copy, " << slice_write_seconds_
         << " s write." << endl;
  }
  if (is_snapshots_)
  {
    cout << "---- Snapshots           : " << snap_count_ << " files, "
         << snap_bytes_ << " bytes, " << snap_write_seconds_ << " seconds."
         << endl;
  }
  cout << "---- Snapshot Host Copy Time : " << snap_host_copy_seconds_
       << " seconds." << endl;
  cout << "---- Snapshot File Write Time : " << snap_write_seconds_
       << " seconds." << endl;
  cout << "---- In Situ Statistics Compute Time : "
       << statistics_compute_seconds_ << " seconds." << endl;
  cout << "---- In Situ Statistics Host Copy Time : "
       << statistics_host_copy_seconds_ << " seconds." << endl;
  cout << "---- In Situ Statistics File Write Time : "
       << statistics_write_seconds_ << " seconds." << endl;

  // Affichage explicite des volumes pour le script d'analyse
  cout << "---- Snapshot Bytes : " << snap_bytes_ << endl;
  unsigned long long in_situ_b = 0;
  if (is_statistics_) {
      // Taille des 4 statistiques stockées : max, min, mean, median (1 float par noeud)
      in_situ_b = static_cast<unsigned long long>(m_mesh->getNumberOfNodes()) * 4 * sizeof(float);
  }
  cout << "---- In Situ Bytes : " << in_situ_b << endl;
  cout << "---- In Situ Statistics Samples : " << statistics_samples_ << endl;
  
  // Volume théorique d'une slice 2D pour l'analyse (Etape 3 du TP)
  unsigned long long nodes_2d = (nb_elements_[0] * m_mesh->getOrder() + 1) * 
                                (nb_elements_[1] * m_mesh->getOrder() + 1);
  unsigned long long slice_bytes = snap_count_ * nodes_2d * sizeof(float);
  cout << "---- Slice Bytes Total : " << slice_bytes << endl;

  cout << "------------------------------------------------ " << endl;

  writeMetrics();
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
  const int nbReceivers = static_cast<int>(rcv_coords_.size());
  pnAtReceiver =
      allocateArray2D<arrayReal>(nbReceivers, num_sample_, "pnAtReceiver");
  // Receivers
  rhsElementRcv = allocateVector<vectorInt>(nbReceivers, "rhsElementRcv");
  rhsWeightsRcv = allocateArray2D<arrayReal>(
      nbReceivers, m_mesh->getNumberOfPointsPerElement(), "RHSWeightRcv");

  if (is_statistics_)
  {
    pnMaxs = allocateArray2D<arrayReal>(m_mesh->getNumberOfNodes(), 1, "pnMaxs");
    pnMins = allocateArray2D<arrayReal>(m_mesh->getNumberOfNodes(), 1, "pnMins");
    pnMeans = allocateArray2D<arrayReal>(m_mesh->getNumberOfNodes(), 1, "pnMeans");
    pnMedians = allocateArray2D<arrayReal>(m_mesh->getNumberOfNodes(), 1, "pnMedians");
  }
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

  // Receivers computation (one element + one set of weights per receiver)
  for (int r = 0; r < static_cast<int>(rcv_coords_.size()); r++)
  {
    const std::array<float, 3>& rcv = rcv_coords_[r];

    int receiver_index = std::min<int>(floor((rcv[0] * ex) / lx), ex - 1) +
                         std::min<int>(floor((rcv[1] * ey) / ly), ey - 1) * ex +
                         std::min<int>(floor((rcv[2] * ez) / lz), ez - 1) * ey *
                             ex;
    rhsElementRcv[r] = receiver_index;

    // Get coordinates of the corners of the receiver element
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

// Read the receivers: from --receivers-file (one "x y z" per line, '#' starts
// a comment, commas allowed), or the single receiver --rcvx/--rcvy/--rcvz.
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
        continue;  // blank or comment-only line
      if (!(iss >> y >> z))
        throw std::runtime_error(opt.receivers_file + ":" +
                                 std::to_string(lineNumber) +
                                 ": expected 'x y z'");
      rcv_coords_.push_back({x, y, z});
    }
    if (rcv_coords_.empty())
      throw std::runtime_error("No receiver found in " + opt.receivers_file);
  }

  // every receiver must lie inside the domain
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

// Write all the sismograms at the end of the simulation:
//   sismos.bin        : nbReceivers x num_sample_ float32, receiver-major
//                        (row r = sismogram of receiver r, no compression)
//   sismos_meta.json  : shape, dt, receiver coordinates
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

// Collect the timings, data sizes and run parameters, and write them as JSON
// (--metrics-file) and/or as one CSV row (--metrics-csv). No-op if neither is
// given. Never stops the program: a failure only prints a warning.
void SEMproxy::writeMetrics()
{
  if (metrics_file_.empty() && metrics_csv_.empty()) return;

  const double mega = 1e6;
  const double tSnap = snap_write_seconds_;
  const double tSismo = is_sismos_ ? sismo_write_seconds_ : 0.0;
  const double tIo = tSnap + tSismo;
  const double tSlice = slice_extract_seconds_ + slice_host_copy_seconds_ +
                        slice_write_seconds_;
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

  RunMetrics m;

  // identification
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

  // parameters of the run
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

  // timings (seconds)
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
  m.addNum("t_other_s",
           t_run_s_ - t_compute_s_ - tIo - t_receivers_s_ -
               tSlice);  // stdout, swap...
  m.addNum("io_fraction", t_run_s_ > 0 ? tIo / t_run_s_ : 0.0);

  // data written
  m.addInt("snapshot_files", snap_count_);
  m.addInt("snapshot_bytes", static_cast<long long>(snap_bytes_));
  m.addInt("nodes_bytes", static_cast<long long>(nodesBytes));
  m.addInt("sismo_bytes", static_cast<long long>(sismoBytes));
  m.addInt("total_bytes", static_cast<long long>(totalBytes));
  m.addNum("snapshot_MBps", tSnap > 0 ? snap_bytes_ / mega / tSnap : 0.0);
  m.addNum("io_MBps", tIo > 0 ? (snap_bytes_ + sismoBytes) / mega / tIo : 0.0);
  // always present (-1 = not measured): a column that appears only in some runs
  // makes RunMetrics::appendCsv refuse the row of the others
  m.addNum("wave_speed_m_s", wave_speed);

  // pressure statistics (--stats): max, min, mean, median, updated in situ
  const unsigned long long statsBytes =
      is_statistics_ ? static_cast<unsigned long long>(m_mesh->getNumberOfNodes()) *
                           4 * sizeof(float)
                     : 0ULL;
  const unsigned long long nodes2d =
      static_cast<unsigned long long>(nb_elements_[0] * m_mesh->getOrder() + 1) *
      static_cast<unsigned long long>(nb_elements_[1] * m_mesh->getOrder() + 1);
  m.addInt("stats", is_statistics_ ? 1 : 0);
  m.addInt("stats_interval", is_statistics_ ? stats_interval_ : 0);
  m.addInt("stats_samples", statistics_samples_);
  m.addNum("t_stats_compute_s", statistics_compute_seconds_);
  m.addNum("t_stats_copy_s", statistics_host_copy_seconds_);
  m.addNum("t_stats_write_s", statistics_write_seconds_);
  m.addInt("stats_bytes", static_cast<long long>(statsBytes));
  m.addNum("t_snapshots_copy_s", snap_host_copy_seconds_);
  // slices (--slice)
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
  m.addNum("t_slices_s", tSlice);
  // what a 2D slice per snapshot would have cost (no slice output yet)
  m.addInt("slice_bytes_theoretical",
           static_cast<long long>(snap_count_ * nodes2d * sizeof(float)));

  // in-situ analyses
  m.addInt("insitu_stats", insitu_stats_on_ ? 1 : 0);
  m.addInt("insitu_velocity", insitu_velocity_on_ ? 1 : 0);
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
  m.addNum("t_insitu_velocity_s", insitu_velocity_s_);
  m.addNum("t_insitu_kmeans_s", insitu_kmeans_s_);
  m.addNum("t_insitu_svd_s", insitu_svd_s_);
  m.addNum("t_insitu_total_s", insitu_stats_s_ + insitu_pod_s_ + insitu_sismo_s_ +
                                   insitu_argmax_s_ + insitu_maps_s_ + insitu_velocity_s_ +
                                   insitu_kmeans_s_ + insitu_svd_s_);
  m.addInt("insitu_bus_field_bytes", static_cast<long long>(insitu_copy_bytes_));
  m.addInt("insitu_bus_result_bytes", static_cast<long long>(insitu_result_bytes_));
  m.addInt("insitu_pod_basis_bytes",
           static_cast<long long>(m_mesh->getNumberOfNodes()) *
               (insitu_pod_rank_ > 0 ? insitu_pod_rank_ + 1 : 0) *
               static_cast<long long>(sizeof(float)));

  // memory of the host process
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
  float sqrtDim3 = 1.73;  // to change for 2d
  float min_spacing = m_mesh->getMinSpacing();
  float v_max = m_mesh->getMaxSpeed();

  float dt = cfl_factor * min_spacing / (sqrtDim3 * v_max);

  return dt;
}

// In-situ analyses --------------------------------------------------------
void SEMproxy::initInsitu(const SemProxyOptions& opt)
{
  insitu_stats_on_ = opt.insitu_stats;
  insitu_on_gpu_ = (opt.insitu_where == "gpu");
  insitu_folder_ = opt.insitu_folder;
  insitu_modes_ = opt.insitu_modes;
  insitu_pod_rank_ = opt.insitu_pod_rank;
  insitu_var_on_ = opt.insitu_var_compare;
  insitu_velocity_on_ = opt.insitu_velocity;
  insitu_svd_on_ = opt.insitu_sismo_svd && !rcv_coords_.empty();
  insitu_kmeans_k_ = opt.insitu_kmeans;
  insitu_maps_on_ = opt.insitu_maps || opt.insitu_kmeans > 0;
  insitu_arrival_rel_ = opt.insitu_arrival_rel;
  {
    double rf = 1e300;
    for (int d = 0; d < 3; d++)
      rf = std::min(rf, static_cast<double>(std::min(src_coord_[d], domain_size_[d] - src_coord_[d])));
    insitu_r_free_ = rf - 30.0;  // same margin as analysis/adhoc_ml.py
  }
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
  insitu_field_on_ = insitu_stats_on_ || opt.insitu_pod_rank > 0 || insitu_var_on_ ||
                     insitu_velocity_on_ || insitu_maps_on_;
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

// Analyse the newest field (column i1 of pnGlobal), before swap(i1, i2).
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

  if (insitu_velocity_on_ || insitu_maps_on_)
  {
    // Where is the largest |p|? Its distance to the source is the crest radius,
    // which grows at the wave speed; the same value also drives the maps.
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
    if (insitu_velocity_on_ && am.v > 0.0)
    {
      const auto t1 = clock::now();
      double r2 = 0.0;
      for (int d = 0; d < 3; d++)
      {
        const double e = static_cast<double>(m_mesh->nodeCoord(am.i, d)) - src_coord_[d];
        r2 += e * e;
      }
      const double r = std::sqrt(r2);
      if (r >= 100.0 && r <= insitu_r_free_) insitu_ols_snap_.add(indexTimeSample * static_cast<double>(dt_), r);
      insitu_velocity_s_ += std::chrono::duration<double>(clock::now() - t1).count();
    }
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
    // Variance comparison. The three algorithms run on the same field, each is
    // timed alone (device ones are fenced). The host ones need the field copied
    // (t_copy), which is the price of a non-parallel algorithm.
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
      t = clk::now();  // full moments (min, max, skew, kurtosis...) for scale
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

// Write the in-situ results (end of the run).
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

  // --- velocity ------------------------------------------------------------
  if (insitu_velocity_on_)
  {
    const auto t0 = std::chrono::steady_clock::now();
    std::ofstream f(insitu_folder_ + "/insitu_velocity.json");
    if (!f) throw std::runtime_error("Cannot write insitu_velocity.json");
    f.precision(12);
    f << "{\n";
    double a, b, se, r2;
    f << "  \"snapshots\": ";
    if (insitu_ols_snap_.fit(a, b, se, r2) && std::isfinite(b) && std::isfinite(se))
      f << "{\"c_estimated\": " << b << ", \"c_stderr\": " << se << ", \"r2\": " << r2
        << ", \"n_snapshots_used\": " << insitu_ols_snap_.n << ", \"free_radius_m\": " << insitu_r_free_
        << ", \"fit_intercept\": " << a << "}";
    else
      f << "null";
    f << ",\n  \"sismos\": ";
    // the sismograms are in memory (pnAtReceiver), saved or not
    if (rcv_coords_.size() >= 3)
    {
      insitu::Ols ols;
      std::vector<float> row(num_sample_);
      for (size_t r = 0; r < rcv_coords_.size(); r++)
      {
        double d2 = 0.0;
        for (int d = 0; d < 3; d++)
        {
          const double e = static_cast<double>(rcv_coords_[r][d]) - src_coord_[d];
          d2 += e * e;
        }
        if (d2 <= 0.0) continue;
        for (int t = 0; t < num_sample_; t++) row[t] = pnAtReceiver(r, t);
        ols.add(std::sqrt(d2), insitu::pickArrival(row, static_cast<double>(dt_)));
      }
      // a flat fit (b == 0, e.g. a null field) gives inf/nan: not valid JSON
      if (ols.fit(a, b, se, r2) && b != 0.0 && std::isfinite(se))
      {
        const double cc = 1.0 / b;
        f << "{\"c_estimated\": " << cc << ", \"c_stderr\": " << se * cc * cc
          << ", \"source_delay_t0\": " << a << ", \"r2\": " << r2
          << ", \"n_receivers\": " << ols.n << "}";
      }
      else
        f << "null";
    }
    else
      f << "null";
    f << "\n}\n";
    insitu_velocity_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  // --- singular values of the sismo matrix ------------------------------------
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
  // --- maps and k-means ---------------------------------------------------------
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

// Prepare the snapshot output: folder, node coordinates, metadata.
// Nothing is done (and nothing is written) if snapshots are disabled.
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

  // Node coordinates: nbNodes x 3 float32, row n = (x, y, z) of node n.
  // Written once, it gives the node <-> coordinates mapping of every snapshot.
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

  // Metadata (JSON) so that a visualisation script knows how to read the files.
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

// Save the newest pressure field. After computeOneStep the new time step is
// stored in column i1 of pnGlobal (updatePressureField writes into i1), so
// this must be called before swap(i1, i2) in run().
void SEMproxy::saveSnapshot(int indexTimeSample)
{
#ifdef USE_KOKKOS
  Kokkos::fence();  // make sure the device is done before reading on the host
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

void SEMproxy::saveMaxField()
{
  const auto start = std::chrono::steady_clock::now();
#ifdef USE_KOKKOS
  Kokkos::fence();  // make sure the device is done before reading on the host
#endif

  const int nbNodes = m_mesh->getNumberOfNodes();
  std::vector<float> max_buffer(nbNodes);
  const auto copyStart = std::chrono::steady_clock::now();
  for (int n = 0; n < nbNodes; n++) 
  {
    max_buffer[n] = pnMaxs(n, 0);
  }
  statistics_host_copy_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - copyStart).count();

  std::string filename = "pnMaxs_field.bin";
  const auto writeStart = std::chrono::steady_clock::now();
  std::ofstream f(filename, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot write " + filename);
  
  f.write(reinterpret_cast<const char*>(max_buffer.data()),
          max_buffer.size() * sizeof(float));
  f.close();
  statistics_write_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - writeStart).count();

  std::cout << "---- Max Field           : 1 file, " 
            << max_buffer.size() * sizeof(float) << " bytes." << std::endl;
}

void SEMproxy::saveMinField()
{
  const auto start = std::chrono::steady_clock::now();
#ifdef USE_KOKKOS
  Kokkos::fence();  // make sure the device is done before reading on the host
#endif

  const int nbNodes = m_mesh->getNumberOfNodes();
  std::vector<float> max_buffer(nbNodes);
  const auto copyStart = std::chrono::steady_clock::now();
  for (int n = 0; n < nbNodes; n++) 
  {
    max_buffer[n] = pnMins(n, 0);
  }
  statistics_host_copy_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - copyStart).count();

  std::string filename = "pnMins_field.bin";
  const auto writeStart = std::chrono::steady_clock::now();
  std::ofstream f(filename, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot write " + filename);
  
  f.write(reinterpret_cast<const char*>(max_buffer.data()),
          max_buffer.size() * sizeof(float));
  f.close();
  statistics_write_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - writeStart).count();

  std::cout << "---- Min Field           : 1 file, " 
            << max_buffer.size() * sizeof(float) << " bytes." << std::endl;
}

void SEMproxy::saveMeanField()
{
  const auto start = std::chrono::steady_clock::now();
#ifdef USE_KOKKOS
  Kokkos::fence();  // make sure the device is done before reading on the host
#endif

  const int nbNodes = m_mesh->getNumberOfNodes();
  std::vector<float> max_buffer(nbNodes);
  const auto copyStart = std::chrono::steady_clock::now();
  for (int n = 0; n < nbNodes; n++) 
  {
    max_buffer[n] = pnMeans(n, 0) /
                    static_cast<float>(std::max(1, statistics_samples_));
  }
  statistics_host_copy_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - copyStart).count();

  std::string filename = "pnMeans_field.bin";
  const auto writeStart = std::chrono::steady_clock::now();
  std::ofstream f(filename, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot write " + filename);
  
  f.write(reinterpret_cast<const char*>(max_buffer.data()),
          max_buffer.size() * sizeof(float));
  f.close();
  statistics_write_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - writeStart).count();

  std::cout << "---- Mean Field           : 1 file, " 
            << max_buffer.size() * sizeof(float) << " bytes." << std::endl;
}

void SEMproxy::saveMedianField()
{
  const auto start = std::chrono::steady_clock::now();
#ifdef USE_KOKKOS
  Kokkos::fence();  // make sure the device is done before reading on the host
#endif

  const int nbNodes = m_mesh->getNumberOfNodes();
  std::vector<float> max_buffer(nbNodes);
  const auto copyStart = std::chrono::steady_clock::now();
  for (int n = 0; n < nbNodes; n++) 
  {
    max_buffer[n] = pnMedians(n, 0);
  }
  statistics_host_copy_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - copyStart).count();

  std::string filename = "pnMedians_field.bin";
  const auto writeStart = std::chrono::steady_clock::now();
  std::ofstream f(filename, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot write " + filename);
  
  f.write(reinterpret_cast<const char*>(max_buffer.data()),
          max_buffer.size() * sizeof(float));
  f.close();
  statistics_write_seconds_ += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - writeStart).count();

  std::cout << "---- Median Field           : 1 file, " 
            << max_buffer.size() * sizeof(float) << " bytes." << std::endl;
}

// Select the plane of nodes {axis = coord} and write its description.
// The plane is snapped to the nearest plane of existing nodes (the Gauss-
// Lobatto-Legendre nodes are not equally spaced, an arbitrary plane would
// cut the elements between nodes): no interpolation, the values are the
// exact nodal values, identical to the ones of a full snapshot. Coordinates
// are rounded to 1e-3 m to group the nodes of a plane, as analysis/adhoc_io.py
// (Plane) does, so that both pick the same nodes.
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

  {  // node indices (into a full snapshot) and coordinates of the plane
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

// Save the plane of the newest pressure field (column i1 of pnGlobal). Only
// the nodes of the plane are gathered on the device and sent to the host,
// instead of the whole field: nodes^(2/3) values instead of nodes. Like
// saveSnapshot, this must be called before swap(i1, i2) in run().
void SEMproxy::saveSlice(int indexTimeSample)
{
  using clock = std::chrono::steady_clock;
  const auto extractStart = clock::now();
#ifdef USE_KOKKOS
  {
    // local copies: the lambda must not capture `this`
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
