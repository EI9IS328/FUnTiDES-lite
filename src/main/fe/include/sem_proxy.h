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

#include "insitu_analysis.h"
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

  /**
   * @brief Save the slice (plane of nodes chosen by --slice-axis/--slice-coord)
   * of the newest pressure field in <slice_folder>/slice_<iteration>.bin.
   * Public on purpose: it contains a KOKKOS_LAMBDA, and nvcc refuses extended
   * lambdas in private or protected member functions.
   * Must be called before swap(i1, i2) in run().
   * @param indexTimeSample iteration index, used in the file name
   */
  void saveSlice(int indexTimeSample);

 private:
  // select the plane of nodes of --slice and write its description
  void initSlices(const SemProxyOptions& opt);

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
  bool is_statistics_ = false;
  int snap_time_interval_ = 10;
  std::string snap_folder_ = "snapshots";
  std::vector<float> snap_buffer_;     
  int snap_count_ = 0;                
  double snap_write_seconds_ = 0.0;   
  double snap_host_copy_seconds_ = 0.0;
  unsigned long long snap_bytes_ = 0; 
  double statistics_compute_seconds_ = 0.0;
  double statistics_host_copy_seconds_ = 0.0;
  double statistics_write_seconds_ = 0.0;
  int stats_interval_ = 10;       // iterations between two --stats updates
  int statistics_samples_ = 0;    // number of fields accumulated in --stats

  // slices
  bool is_slices_ = false;
  int slice_interval_ = 10;
  int slice_axis_ = 2;               // 0 = x, 1 = y, 2 = z
  float slice_coord_actual_ = 0.f;   // plane of nodes really used
  std::string slice_folder_ = "slices";
  int slice_nodes_ = 0;              // nodes in the plane
  vectorInt slice_idx_;              // their global indices
  arrayReal slice_buf_;              // gathered values (slice_nodes_ x 1)
  std::vector<float> slice_host_;
  int slice_count_ = 0;
  unsigned long long slice_bytes_ = 0;
  double slice_extract_seconds_ = 0.0;   // gather on the device
  double slice_host_copy_seconds_ = 0.0; // device -> host
  double slice_write_seconds_ = 0.0;     // file

  // in-situ analyses (see insitu_analysis.h)
  void initInsitu(const SemProxyOptions& opt);
  void insituField(int indexTimeSample);   // stats + POD of newest field
  void finishInsitu();                     // write the results
  bool insitu_stats_on_ = false;
  bool insitu_on_gpu_ = true;
  int insitu_interval_ = 10;
  std::string insitu_folder_ = "insitu";
  bool insitu_modes_ = false;
  int insitu_pod_rank_ = 0;  // requested max rank (0 = POD off)
  bool insitu_var_on_ = false;
  bool insitu_field_on_ = false;  // any analysis that looks at the field
  bool insitu_any_ = false;       // any in-situ output at all
  bool insitu_velocity_on_ = false;
  bool insitu_svd_on_ = false;
  bool insitu_maps_on_ = false;
  int insitu_kmeans_k_ = 0;
  double insitu_arrival_rel_ = 1e-3;
  double insitu_r_free_ = 0.0;      // radius beyond which the wave hits a face
  double insitu_global_max_ = 0.0;  // running max |p| over the analysed fields
  int insitu_last_it_ = 0;
  insitu::Ols insitu_ols_snap_;
  std::unique_ptr<insitu::SismoGram> insitu_gram_;
#ifdef USE_KOKKOS
  std::unique_ptr<insitu::NodeMaps> insitu_maps_;
#endif
  double insitu_argmax_s_ = 0.0, insitu_maps_s_ = 0.0, insitu_velocity_s_ = 0.0;
  double insitu_kmeans_s_ = 0.0, insitu_svd_s_ = 0.0;
  std::vector<double> insitu_var_offsets_;
  struct VarRow
  {
    int iteration;
    double offset, ref, naive, welford, chan;
    double t_naive, t_welford, t_chan, t_moments, t_copy, t_ref;
  };
  std::vector<VarRow> insitu_var_rows_;
  struct InsituRow
  {
    int iteration;
    insitu::Moments m;
  };
  std::vector<InsituRow> insitu_rows_;
  std::vector<insitu::SismoAccumulator> insitu_sismo_;
  std::vector<float> insitu_host_buf_;
#ifdef USE_KOKKOS
  std::unique_ptr<insitu::StreamingPOD> insitu_pod_;
#endif
  int insitu_calls_ = 0;
  double insitu_stats_s_ = 0.0;   // field statistics (incl. copy on host path)
  double insitu_copy_s_ = 0.0;    // copy device -> host (host path only)
  double insitu_pod_s_ = 0.0;     // streaming POD update
  double insitu_sismo_s_ = 0.0;   // sismo accumulators
  unsigned long long insitu_copy_bytes_ = 0;    // field bytes sent to the host
  unsigned long long insitu_result_bytes_ = 0;  // reduction results read back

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
