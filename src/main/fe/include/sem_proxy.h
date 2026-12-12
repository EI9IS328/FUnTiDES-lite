//************************************************************************
//   proxy application v.0.0.1
//
//  semproxy.hpp: the main interface of SEM proxy application
//
//************************************************************************

#ifndef SEMPROXY_HPP_
#define SEMPROXY_HPP_

#include <data_type.h>
#include <model_struct.h>
#include <model_unstruct.h>
#include <solver_factory.h>
#include <utils.h>

#include <chrono>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "sem_proxy_options.h"

/**
 * @class SEMproxy
 */

class SEMproxy
{
 public:
  /**
   * @brief Constructor of the SEMproxy class
   */
  SEMproxy(const SemProxyOptions& cfg);

  /**
   * @brief Destructor of the SEMproxy class
   */
  ~SEMproxy(){};

  /**
   * @brief Initialize the simulation.
   * @post run()
   */
  void initFiniteElem()
  {
    init_arrays();
    init_source();
  };

  /**
   * @brief Run the simulation.
   * @pre This must be called after init()
   * @post Optional printout performance resutls
   */
  void run();

  /**
   * @brief Computes optimal time step using CFL stability condition for seismic
   * wave propagation
   *
   * Calculates the maximum stable time step for explicit finite difference
   * schemes using the CFL condition: dt ≤ CFL_factor × min_spacing / (√D ×
   * v_max) where D is the number of dimension.
   *
   * @param cfl_factor Stability factor (0.5-0.7 for 2nd-order, 0.3-0.4 for
   * higher-order schemes)
   * @return dt the max timestep.
   *
   * @note Typical values: 0.5-0.7 for 2nd-order, 0.3-0.4 for higher-order
   * schemes
   * @warning Must be called before time-stepping loop to ensure numerical
   * stability
   *
   */
  float find_cfl_dt(float cfl_factor);

  /**
   * @brief Save the current pressure field (newest column of pnGlobal) as
   * raw float32 values, one value per node, in
   * <snap_folder>/snapshot_<iteration>.bin (no compression).
   * Node n of a snapshot matches row n of <snap_folder>/nodes.bin.
   * @param indexTimeSample iteration index, used in the file name
   */
  void saveSnapshot(int indexTimeSample);

 private:
  // write nodes.bin (node coordinates) and snapshots_meta.json
  void initSnapshots(const SemProxyOptions& opt);

  // fill rcv_coords_ from --receivers-file, or from --rcvx/--rcvy/--rcvz
  void loadReceivers(const SemProxyOptions& opt);

  // write sismos.bin and sismos_meta.json (called at the end of run())
  void saveSismos();

  // write the run metrics (JSON and/or CSV) at the end of run()
  void writeMetrics();

  void saveMaxField();
  void saveMinField();
  void saveMeanField();
  void saveMedianField();

  void savePPM();

  // metrics
  std::string metrics_file_;
  std::string metrics_csv_;
  std::string run_label_;
  std::string opt_implem_, opt_method_, opt_mesh_;
  std::chrono::steady_clock::time_point t_ctor_start_;
  double t_init_s_ = 0.0;         // constructor: mesh, solver init, arrays
  double t_compute_s_ = 0.0;      // sum of computeOneStep (device synchronised)
  double t_receivers_s_ = 0.0;    // receiver extraction in the time loop
  double t_run_s_ = 0.0;          // whole run(): compute + outputs

  // sismograms
  bool is_sismos_ = false;
  std::string sismo_folder_ = "sismos";
  double sismo_write_seconds_ = 0.0;
  int i1 = 0;
  int i2 = 1;

  // proper to cartesian mesh
  // or any structured mesh
  int nb_elements_[3] = {0};
  int nb_nodes_[3] = {0};
  std::array<float, 3> src_coord_ = {0};
  std::vector<std::array<float, 3>> rcv_coords_;
  float domain_size_[3] = {0};

  // snapshots
  bool is_snapshots_ = false;
  int snap_time_interval_ = 10;
  std::string snap_folder_ = "snapshots";
  std::vector<float> snap_buffer_;     
  int snap_count_ = 0;                
  double snap_write_seconds_ = 0.0;   
  double snap_host_copy_seconds_ = 0.0;
  unsigned long long snap_bytes_ = 0; 
  
  // physics
  bool isElastic_;
  
  // time parameters
  float dt_;
  float timemax_;
  int num_sample_;
  // source parameters
  const int myNumberOfRHS = 1;
  const float f0 = 5.;
  const int sourceOrder = 2;
  int myElementSource = 0;

  std::shared_ptr<model::ModelApi<float, int>> m_mesh;
  std::unique_ptr<SEMSolverBase> m_solver;
  SolverUtils myUtils;
  
  // arrays
  arrayReal myRHSTerm;
  arrayReal pnGlobal;
  vectorInt rhsElement;
  vectorInt rhsElementRcv;
  arrayReal rhsWeights;
  arrayReal rhsWeightsRcv;
  arrayReal pnAtReceiver;

  // statistics
  arrayReal pnMaxs;
  arrayReal pnMins;
  arrayReal pnMeans;
  arrayReal pnMedians;
  float wave_speed = -1.0f;
  bool is_statistics_ = false;
  double statistics_compute_seconds_ = 0.0;
  double statistics_host_copy_seconds_ = 0.0;
  double statistics_write_seconds_ = 0.0;

  // PPM
  bool is_ppm = false;
  int ppm_time_interval = 10;

  // initialize source and RHS
  void init_source();

  // allocate arrays and vectors
  void init_arrays();

  // private methods to pars argv options
  int getPhysic(string physicArg);
  SolverFactory::implemType getImplem(string implemArg);
  SolverFactory::methodType getMethod(string methodArg);
  SolverFactory::meshType getMesh(string meshArg);
};

#endif /* SEMPROXY_HPP_ */
