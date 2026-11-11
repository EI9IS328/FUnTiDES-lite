#pragma once

#include <cxxopts.hpp>
#include <stdexcept>
#include <string>

class SemProxyOptions
{
 public:
  // Defaults
  int order = 2;
  int ex = 50, ey = 50, ez = 50;
  float lx = 2000.f, ly = 2000.f, lz = 2000.f;
  float srcx = 1010.f, srcy = 1010.f, srcz = 1010.f;
  float rcvx = 1410.f, rcvy = 1010.f, rcvz = 1010.f;
  std::string implem = "makutu";  // makutu|shiva
  std::string method = "sem";     // sem|dg
  std::string mesh = "cartesian";
  float dt = 0.001;
  float timemax = 1.5;
  bool autodt = false;
  // sponge boundaries parameters
  float boundaries_size = 0;
  bool surface_sponge = false;
  float taper_delta = 0.015;
  // Boolean to tell if the model is charged on nodes or on element
  bool isModelOnNodes = false;
  bool isElastic = false;

  // sismograms (pressure at a list of receivers, saved at the end)
  bool sismos = false;                    // enable sismogram saving
  bool sismos_save = true;                // false: keep the sismograms in memory
                                          // (in-situ analyses only), no file
  std::string receivers_file = "";         // text file: one "x y z" per line
  std::string sismo_folder = "sismos";   // output folder

  // snapshots (full pnGlobal wavefield saved at regular intervals)
  bool snapshots = true;                       
  int snap_interval = 10;                       
  std::string snap_folder = "snapshots";        
  bool stats = false;
  // slices: one plane of nodes of the pressure field, saved at regular
  // intervals (a 2D output instead of the whole 3D snapshot)
  bool slice = false;
  std::string slice_axis = "z";   // x|y|z: normal of the plane
  float slice_coord = -1.f;        // position on that axis (< 0: middle of the domain)
  int slice_interval = 0;          // 0 = --snap-interval
  std::string slice_folder = "slices";
  int stats_interval = 0;                       // iterations between two updates of
                                                // the --stats fields (0 = --snap-interval)

  // in-situ analyses (computed during the run, no file is read)
  bool insitu_stats = false;        // Welford statistics of pnGlobal + sismos
  std::string insitu_where = "gpu"; // gpu: parallel_reduce | host: copy first
  int insitu_pod_rank = 0;          // streaming POD, max number of modes (0=off)
  int insitu_interval = 0;          // iterations between two in-situ analyses
                                    // (0 = same as --snap-interval)
  std::string insitu_folder = "insitu";  // output folder
  bool insitu_modes = false;        // also write the POD modes (N x rank floats)
  bool insitu_velocity = false;     // wave speed: snapshots (streaming) + sismos
  bool insitu_sismo_svd = false;    // singular values of the sismo matrix (flux)
  int insitu_kmeans = 0;            // k-means (k in [2,8]) on per-node maps
  bool insitu_maps = false;         // per-node maps (max |p|, first arrival, peak)
  float insitu_arrival_rel = 1e-3f; // first arrival: |p| >= rel * running max
  bool insitu_var_compare = false;  // compare 3 variance algorithms (result+time)
  std::string insitu_var_offsets = "0";  // comma list: offsets added to p

  // run metrics (timings, data sizes, parameters of the run)
  std::string metrics_file = "";  // JSON, one file per run ("" = disabled)
  std::string metrics_csv = "";   // CSV, one row appended per run
  std::string run_label = "";     // free tag stored in the metrics

  void validate() const
  {
    if ((snapshots || stats) && snap_interval <= 0)
      throw std::runtime_error("snap-interval must be > 0");
    if (stats_interval < 0)
      throw std::runtime_error("stats-interval must be >= 0");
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

  // Bind CLI flags to this instance (no --help here)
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
        "insitu-velocity",
        "In-situ wave speed: regression of the crest radius (snapshots, "
        "streaming) and arrival times (sismos)",
        cxxopts::value<bool>(o.insitu_velocity))(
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
        cxxopts::value<std::string>(o.run_label));
  }
};
