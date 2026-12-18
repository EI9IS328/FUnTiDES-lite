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
  void initSlices(const SemProxyOptions& opt);

  void initSnapshots(const SemProxyOptions& opt);
  
  void initPpm(const SemProxyOptions& opt);

  void savePPM(int indexTimeSample);

  void colorMap(float v, int& r, int& g, int& b);

  void loadReceivers(const SemProxyOptions& opt);

  void saveSismos();

  void writeMetrics();

  // Copies a per-node statistics field (nodes x 1) to the host, divides it
  // by divisor and writes it as raw float32 to filename.
  template <class Field>
  void saveField(const Field& field, const std::string& filename,
                 const std::string& label, float divisor = 1.0f);

  void savePPM();

  std::string metrics_file_;
  std::string metrics_csv_;
  std::string run_label_;
  std::string opt_implem_, opt_method_, opt_mesh_;
  std::chrono::steady_clock::time_point t_ctor_start_;
  double t_init_s_ = 0.0;        
  double t_compute_s_ = 0.0;     
  double t_receivers_s_ = 0.0;    
  double t_run_s_ = 0.0;    

  std::vector<float> speed_peak_abs_;
  float speed_rel_ = 0.05f;
  double speed_c_ = -1.0, speed_t0_ = 0.0, speed_r2_ = 0.0;
  double t_speed_s_ = 0.0;     

  bool is_sismos_ = false;
  std::string sismo_folder_ = "sismos";
  double sismo_write_seconds_ = 0.0;
  int i1 = 0;
  int i2 = 1;

  int nb_elements_[3] = {0};
  int nb_nodes_[3] = {0};
  std::array<float, 3> src_coord_ = {0};
  std::vector<std::array<float, 3>> rcv_coords_;
  float domain_size_[3] = {0};

  bool is_snapshots_ = false;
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
  int print_interval_ = 50;
  int stats_interval_ = 10;
  std::string stats_folder_ = "stats";      
  int statistics_samples_ = 0;    

  bool is_slices_ = false;
  int slice_interval_ = 10;
  int slice_axis_ = 2;               
  float slice_coord_actual_ = 0.f;  
  std::string slice_folder_ = "slices";
  int slice_nodes_ = 0;              
  vectorInt slice_idx_;             
  arrayReal slice_buf_;              
  std::vector<float> slice_host_;
  int slice_count_ = 0;
  unsigned long long slice_bytes_ = 0;
  double slice_extract_seconds_ = 0.0;   
  double slice_host_copy_seconds_ = 0.0; 
  double slice_write_seconds_ = 0.0;     

  void initInsitu(const SemProxyOptions& opt);
  void insituField(int indexTimeSample); 
  void finishInsitu();                     
  bool insitu_stats_on_ = false;
  bool insitu_on_gpu_ = true;
  int insitu_interval_ = 10;
  std::string insitu_folder_ = "insitu";
  bool insitu_modes_ = false;
  int insitu_pod_rank_ = 0;  
  bool insitu_var_on_ = false;
  bool insitu_field_on_ = false; 
  bool insitu_any_ = false;      
  bool insitu_svd_on_ = false;
  bool insitu_maps_on_ = false;
  int insitu_kmeans_k_ = 0;
  double insitu_arrival_rel_ = 1e-3;
  double insitu_global_max_ = 0.0; 
  int insitu_last_it_ = 0;
  std::unique_ptr<insitu::SismoGram> insitu_gram_;
#ifdef USE_KOKKOS
  std::unique_ptr<insitu::NodeMaps> insitu_maps_;
#endif
  double insitu_argmax_s_ = 0.0, insitu_maps_s_ = 0.0;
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
  double insitu_stats_s_ = 0.0;  
  double insitu_copy_s_ = 0.0;    
  double insitu_pod_s_ = 0.0;     
  double insitu_sismo_s_ = 0.0;  
  unsigned long long insitu_copy_bytes_ = 0;    
  unsigned long long insitu_result_bytes_ = 0; 

  bool isElastic_;

  // time parameters
  float dt_;
  float timemax_;
  int num_sample_;

  const int myNumberOfRHS = 1;
  const float f0 = 5.;
  const int sourceOrder = 2;
  int myElementSource = 0;

  std::shared_ptr<model::ModelApi<float, int>> m_mesh;
  std::unique_ptr<SEMSolverBase> m_solver;
  SolverUtils myUtils;

  arrayReal myRHSTerm;
  arrayReal pnGlobal;
  vectorInt rhsElement;
  vectorInt rhsElementRcv;
  arrayReal rhsWeights;
  arrayReal rhsWeightsRcv;
  arrayReal pnAtReceiver;

  arrayReal pnMaxs;
  arrayReal pnMins;
  arrayDouble pnMeans;  // sum of the samples, in double to keep precision
  arrayReal pnMedians;
  float wave_speed = -1.0f;
  bool is_statistics_ = false;

  bool ppm_ = false;
  int ppm_interval_ = 50;
  std::string ppm_format_ = "P3";
  int ppm_width_ = 400;
  int ppm_height_ = 0;
  std::string ppm_folder_ = "ppm";
  std::vector<int> ppm_nodes_;

  void init_source();
  
  void init_arrays();
  int getPhysic(string physicArg);
  SolverFactory::implemType getImplem(string implemArg);
  SolverFactory::methodType getMethod(string methodArg);
  SolverFactory::meshType getMesh(string meshArg);
};

#endif /* SEMPROXY_HPP_ */
