#pragma once

#include <cxxopts.hpp>
#include <stdexcept>
#include <string>

class SemProxyOptions
{
 public:
  int order = 2;
  int ex = 50, ey = 50, ez = 50;
  float lx = 2000.f, ly = 2000.f, lz = 2000.f;
  float srcx = 1010.f, srcy = 1010.f, srcz = 1010.f;
  float rcvx = 1410.f, rcvy = 1010.f, rcvz = 1010.f;
  std::string implem = "makutu"; 
  std::string method = "sem";    
  std::string mesh = "cartesian";
  float dt = 0.001;
  float timemax = 1.5;
  bool autodt = false;
  float boundaries_size = 0;
  bool surface_sponge = false;
  float taper_delta = 0.015;
  bool isModelOnNodes = false;
  bool isElastic = false;

  bool sismos = false;                   
  bool sismos_save = true;                
  std::string receivers_file = "";         
  std::string sismo_folder = "sismos";  

  bool snapshots = false;                      
  int snap_interval = 10;                       
  std::string snap_folder = "snapshots";        
  bool stats = false;
  std::string stats_folder = "stats";
  bool slice = false;
  std::string slice_axis = "z";  
  float slice_coord = -1.f;       
  int slice_interval = 0;          
  std::string slice_folder = "slices";
  int print_interval = 50;  // 0 = no progress print
  int stats_interval = 0;                       

  bool insitu_stats = false;        
  std::string insitu_where = "gpu"; 
  int insitu_pod_rank = 0;         
  int insitu_interval = 0;          
                                    
  std::string insitu_folder = "insitu"; 
  bool insitu_modes = false;       
  bool insitu_sismo_svd = false;    
  int insitu_kmeans = 0;           
  bool insitu_maps = false;         
  float insitu_arrival_rel = 1e-3f;
  bool insitu_var_compare = false;  
  std::string insitu_var_offsets = "0";  

  std::string metrics_file = ""; 
  std::string metrics_csv = "";  
  std::string run_label = "";    

  bool ppm = false;
  int ppm_interval = 50;
  std::string ppm_format = "P3";
  int ppm_width = 400;
  std::string ppm_folder = "ppm";

  void validate() const
  {
    if (snapshots && snap_interval <= 0)
      throw std::runtime_error("snap-interval must be > 0");
    if (print_interval < 0)
      throw std::runtime_error("print-interval must be >= 0");
    if (stats_interval < 0)
      throw std::runtime_error("stats-interval must be >= 0");
    // --stats only falls back on --snap-interval when --stats-interval is 0
    if (stats && stats_interval == 0 && snap_interval <= 0)
      throw std::runtime_error("stats-interval or snap-interval must be > 0");
    if (slice)
    {
      if (slice_axis != "x" && slice_axis != "y" && slice_axis != "z")
        throw std::runtime_error("slice-axis must be x, y or z");
      if (slice_interval < 0)
        throw std::runtime_error("slice-interval must be >= 0");
      if (slice_interval == 0 && snap_interval <= 0)
        throw std::runtime_error("slice-interval or snap-interval must be > 0");
      const float len = slice_axis == "x" ? lx : (slice_axis == "y" ? ly : lz);
      if (slice_coord > len)
        throw std::runtime_error("slice-coord is outside the domain");
    }
    if (insitu_where != "gpu" && insitu_where != "host")
      throw std::runtime_error("insitu-where must be gpu or host");
    if (insitu_kmeans != 0 && (insitu_kmeans < 2 || insitu_kmeans > 8))
      throw std::runtime_error("insitu-kmeans must be 0 or in [2, 8]");
    if (insitu_pod_rank < 0 || insitu_pod_rank > 63)
      throw std::runtime_error("insitu-pod-rank must be in [0, 63]");
    if (insitu_interval < 0)
      throw std::runtime_error("insitu-interval must be >= 0");
    if (order < 1) throw std::runtime_error("order must be >= 1");
    if (ex <= 0 || ey <= 0 || ez <= 0)
      throw std::runtime_error("ex/ey/ez must be > 0");
    if (lx <= 0 || ly <= 0 || lz <= 0)
      throw std::runtime_error("lx/ly/lz must be > 0");
  }

  static void bind_cli(cxxopts::Options& opts, SemProxyOptions& o)
  {
    opts.add_options()("o,order", "Order of approximation",
                       cxxopts::value<int>(o.order))(
        "ex", "Number of elements on X (Cartesian mesh)",
        cxxopts::value<int>(o.ex))("ey",
                                   "Number of elements on Y (Cartesian mesh)",
                                   cxxopts::value<int>(o.ey))(
        "ez", "Number of elements on Z (Cartesian mesh)",
        cxxopts::value<int>(o.ez))("lx", "Domain size X (Cartesian)",
                                   cxxopts::value<float>(o.lx))(
        "ly", "Domain size Y (Cartesian)", cxxopts::value<float>(o.ly))(
        "lz", "Domain size Z (Cartesian)", cxxopts::value<float>(o.lz))(
        "implem", "Implementation: makutu|shiva",
        cxxopts::value<std::string>(o.implem))(
        "method", "Method: sem|dg", cxxopts::value<std::string>(o.method))(
        "mesh", "Mesh: cartesian|ucartesian",
        cxxopts::value<std::string>(o.mesh))(
        "dt", "Time step selection in s (default = 0.001s)",
        cxxopts::value<float>(o.dt))(
        "timemax", "Duration of the simulation in s (default = 1.5s)",
        cxxopts::value<float>(o.timemax))(
        "auto-dt", "Select automatique dt via CFL equation.",
        cxxopts::value<bool>(o.autodt))(
        "boundaries-size", "Size of absorbing boundaries (meters)",
        cxxopts::value<float>(o.boundaries_size))(
        "sponge-surface", "Considere the surface's nodes as non sponge nodes",
        cxxopts::value<bool>(o.surface_sponge))(
        "taper-delta", "Taper delta for sponge boundaries value",
        cxxopts::value<float>(o.taper_delta))(
        "is-model-on-nodes",
        "Boolean to tell if the model is charged on nodes (true) or on element "
        "(false)",
        cxxopts::value<bool>(o.isModelOnNodes))(
        "is-elastic", "Elastic simulation", cxxopts::value<bool>(o.isElastic))(
        "snapshots", "Save pnGlobal snapshots during the simulation",
        cxxopts::value<bool>(o.snapshots))(
        "snap-interval",
        "Number of iterations between two snapshots (default = 10)",
        cxxopts::value<int>(o.snap_interval))(
        "snap-folder", "Output folder of the snapshots (default = snapshots)",
        cxxopts::value<std::string>(o.snap_folder))(
        "stats", "Calculate and save pressure field statistics",
        cxxopts::value<bool>(o.stats))(
        "stats-interval",
        "Iterations between two updates of the --stats fields "
        "(0 = same as --snap-interval; 1 = every time step)",
        cxxopts::value<int>(o.stats_interval))(
        "print-interval",
        "Iterations between two progress prints of the solution (0 = none; "
        "use 0 for benchmarks)",
        cxxopts::value<int>(o.print_interval))(
        "stats-folder", "Output folder of the --stats fields (default = stats)",
        cxxopts::value<std::string>(o.stats_folder))(
        "slice",
        "Save one plane (slice) of the pressure field every "
        "--slice-interval iterations, extracted on the device",
        cxxopts::value<bool>(o.slice))(
        "slice-axis", "Normal axis of the slice: x|y|z (default z)",
        cxxopts::value<std::string>(o.slice_axis))(
        "slice-coord",
        "Position of the slice on its axis, in m. The nearest plane of "
        "nodes is used (default: middle of the domain)",
        cxxopts::value<float>(o.slice_coord))(
        "slice-interval",
        "Iterations between two slices (0 = same as --snap-interval)",
        cxxopts::value<int>(o.slice_interval))(
        "slice-folder", "Output folder of the slices (default = slices)",
        cxxopts::value<std::string>(o.slice_folder))(
        "sismos", "Save the sismograms at the end of the simulation",
        cxxopts::value<bool>(o.sismos))(
        "receivers-file",
        "Text file with one receiver per line: x y z (implies --sismos). "
        "Without it, the single receiver --rcvx/--rcvy/--rcvz is used",
        cxxopts::value<std::string>(o.receivers_file))(
        "sismos-save",
        "Write the sismograms to disk (default true). --sismos-save=false "
        "keeps them in memory: the in-situ analyses still see them",
        cxxopts::value<bool>(o.sismos_save))(
        "sismo-folder", "Output folder of the sismograms (default = sismos)",
        cxxopts::value<std::string>(o.sismo_folder))(
        "insitu-stats",
        "In-situ Welford statistics of the pressure field and of the sismos",
        cxxopts::value<bool>(o.insitu_stats))(
        "insitu-where",
        "Where the field statistics are computed: gpu (parallel_reduce, only "
        "the result is read) or host (the field is copied first)",
        cxxopts::value<std::string>(o.insitu_where))(
        "insitu-pod-rank",
        "In-situ streaming POD with at most this many modes (0 = off)",
        cxxopts::value<int>(o.insitu_pod_rank))(
        "insitu-interval",
        "Iterations between two in-situ analyses (0 = --snap-interval)",
        cxxopts::value<int>(o.insitu_interval))(
        "insitu-folder", "Output folder of the in-situ results",
        cxxopts::value<std::string>(o.insitu_folder))(
        "insitu-modes", "Also write the POD modes (insitu_pod_modes.bin)",
        cxxopts::value<bool>(o.insitu_modes))(
        "insitu-sismo-svd",
        "In-situ singular values of the sismo matrix (streaming Gram matrix)",
        cxxopts::value<bool>(o.insitu_sismo_svd))(
        "insitu-kmeans",
        "In-situ k-means (k in 2..8) on streaming per-node maps (0 = off)",
        cxxopts::value<int>(o.insitu_kmeans))(
        "insitu-maps",
        "Write per-node maps: max |p|, first arrival, peak time",
        cxxopts::value<bool>(o.insitu_maps))(
        "insitu-arrival-rel",
        "First-arrival threshold relative to the running max |p| (default 1e-3). Amplitude decays like 1/r: a threshold too close to 1 never reaches far nodes",
        cxxopts::value<float>(o.insitu_arrival_rel))(
        "insitu-var-compare",
        "Compare naive E[x^2]-E[x]^2, classic Welford and Welford+Chan "
        "variances of the field (accuracy and time)",
        cxxopts::value<bool>(o.insitu_var_compare))(
        "insitu-var-offsets",
        "Comma-separated offsets added to the field before the variance "
        "comparison (stress test: 0,1e3,1e5)",
        cxxopts::value<std::string>(o.insitu_var_offsets))(
        "metrics-file", "Write the run metrics (timings, sizes) as JSON",
        cxxopts::value<std::string>(o.metrics_file))(
        "metrics-csv", "Append the run metrics as one row of this CSV file",
        cxxopts::value<std::string>(o.metrics_csv))(
        "run-label", "Free label stored in the metrics (e.g. benchmark case)",
        cxxopts::value<std::string>(o.run_label))(
        "ppm", "Calculate PPM imgs",
        cxxopts::value<bool>(o.ppm))(
        "ppm_interval", "Time interval between the computation of 2 PPM imgs",
        cxxopts::value<int>(o.ppm_interval))(
        "ppm-format", "PPM format (P3,P6)",
        cxxopts::value<std::string>(o.ppm_format))(
        "ppm-width", "Width of PPM",
        cxxopts::value<int>(o.ppm_width))(
        "ppm-folder", "Output of PPM",
        cxxopts::value<std::string>(o.ppm_folder));
  }
};
