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
  std::string mode = "ad-hoc";
  std::string outputs = "both";
  bool fsync_outputs = false;
  bool no_phase_timers = false;
  bool trace_solver_steps = false;
  bool quiet_steps = false;
  std::string histogram_edges_file;
  std::string extrema_backend;  // Empty preserves the existing automatic path.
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
  // snapshots
  bool is_snapshots_ = false;
  bool peak_pressure = false;
  int snap_time_interval_ = 50;
  std::string snap_folder_ = ".";
  bool is_slices_ = false;
  bool slice_bin_ = false;
  std::string slice_plane_ = "xy";
  float slice_position_ = -1;
  std::string ppm_format = "p6";  // p6 (binary) | p3 (text)
  std::string recepteur_file_ = "";
  int quantize_bits = 0;
  bool quantization_reference = false;
  bool rle_adaptive = false;  // per snapshot: keep RLE only if smaller
  bool rle = false;
  bool sismos_rle_only = false;
  std::string rle_folder = "rle";
  
  void validate() const
  {
    if (mode != "ad-hoc" && mode != "in-situ")
      throw std::runtime_error("mode must be ad-hoc or in-situ");
    if (outputs != "both" && outputs != "snapshots" && outputs != "sismograms")
      throw std::runtime_error("outputs must be both, snapshots or sismograms");
    // The timing control uses the raw snapshot workflow. Advanced analyses
    // have their own clocks and would invalidate the control.
    if ((no_phase_timers || trace_solver_steps) &&
        (mode != "ad-hoc" || outputs != "snapshots" || is_slices_ || slice_bin_ ||
         peak_pressure || rle || sismos_rle_only || quantize_bits))
      throw std::runtime_error("Timing controls require ad-hoc snapshots without additional treatments");
    if (trace_solver_steps && no_phase_timers)
      throw std::runtime_error("trace-solver-steps requires phase timers");
    if (!histogram_edges_file.empty() && (mode != "in-situ" || outputs == "sismograms"))
      throw std::runtime_error("histogram-edges requires in-situ snapshot analysis");
    if (!extrema_backend.empty())
    {
      if (extrema_backend != "cpu" && extrema_backend != "kokkos")
        throw std::runtime_error("extrema-backend must be cpu or kokkos");
      if (mode != "in-situ" || outputs != "snapshots")
        throw std::runtime_error("extrema-backend requires in-situ and snapshots-only outputs");
#ifndef USE_KOKKOS
      throw std::runtime_error("Measured extrema require a Kokkos build");
#endif
    }
    if (order < 1) throw std::runtime_error("order must be >= 1");
    if (ex <= 0 || ey <= 0 || ez <= 0)
      throw std::runtime_error("ex/ey/ez must be > 0");
    if (lx <= 0 || ly <= 0 || lz <= 0)
      throw std::runtime_error("lx/ly/lz must be > 0");
    if (quantize_bits != 0 && quantize_bits != 8 && quantize_bits != 16)
      throw std::runtime_error("quantize-bits must be 0, 8 or 16");
    if (quantize_bits != 0 && outputs == "sismograms")
      throw std::runtime_error("quantize-bits requires snapshot output");
    if (quantization_reference &&
        (quantize_bits == 0 || mode != "ad-hoc" || outputs != "snapshots" || rle))
      throw std::runtime_error("quantization-reference requires ad-hoc snapshots with quantization and no RLE");
    if (rle_adaptive && (quantize_bits == 0 || !rle))
      throw std::runtime_error("rle-adaptive requires --quantize-bits and --rle");
    if (sismos_rle_only && (mode != "ad-hoc" || outputs == "snapshots"))
      throw std::runtime_error("sismos-rle-only requires ad-hoc sismogram output");
    if (sismos_rle_only && rle_folder.empty())
      throw std::runtime_error("sismos-rle-only requires a non-empty rle-folder");
    if (slice_bin_ && outputs == "sismograms")
      throw std::runtime_error("slice-bin requires snapshot output");
    if (peak_pressure && outputs == "sismograms")
      throw std::runtime_error("peak-pressure requires snapshot output");
    const bool slices = is_slices_ || slice_bin_;
    if (slices && slice_plane_ != "xy" && slice_plane_ != "xz" && slice_plane_ != "yz")
      throw std::runtime_error("slice-plane must be xy, xz or yz");
    if (ppm_format != "p6" && ppm_format != "p3")
      throw std::runtime_error("ppm-format must be p6 or p3");
    if ((is_snapshots_ || slices || mode == "in-situ" || rle || quantize_bits != 0) &&
        snap_time_interval_ <= 0)
      throw std::runtime_error("snapshot interval must be > 0");
    if (((mode == "ad-hoc" && is_snapshots_) || slices || peak_pressure || quantize_bits != 0)
        && snap_folder_.empty())
      throw std::runtime_error("snapshot folder must not be empty");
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
        "mode", "Analysis workflow: ad-hoc (default) | in-situ",
        cxxopts::value<std::string>(o.mode))(
        "outputs", "Outputs/analyses to enable: both (default) | snapshots | sismograms",
        cxxopts::value<std::string>(o.outputs))(
        "fsync-outputs", "Sync each raw snapshot, mesh, sismogram, binary slice, PPM and statistics file",
        cxxopts::value<bool>(o.fsync_outputs))(
        "no-phase-timers", "Disable phase timers for the raw ad-hoc snapshots workflow",
        cxxopts::value<bool>(o.no_phase_timers))(
        "trace-solver-steps", "Record the time of each computeOneStep call in metrics.json",
        cxxopts::value<bool>(o.trace_solver_steps))(
        "quiet-steps", "Skip periodic pressure diagnostics and their host reads",
        cxxopts::value<bool>(o.quiet_steps))(
        "histogram-edges", "Text file with one pressure bin edge per line (in-situ snapshots)",
        cxxopts::value<std::string>(o.histogram_edges_file))(
        "extrema-backend", "Measured snapshot extrema: cpu | kokkos (default: automatic, uninstrumented)",
        cxxopts::value<std::string>(o.extrema_backend))(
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
        "is-snapshots", "Save pressure snapshots in ad-hoc mode",
        cxxopts::value<bool>(o.is_snapshots_))(
        "peak-pressure", "Save the maximum absolute pressure at each node over all time steps",
        cxxopts::value<bool>(o.peak_pressure))(
        "snap-time-interval", "Steps between snapshot writes (ad-hoc) or field analyses (in-situ)",
        cxxopts::value<int>(o.snap_time_interval_))(
        "snap-folder", "Directory for snapshots, slices and the peak pressure map",
        cxxopts::value<std::string>(o.snap_folder_))(        
        "is-slices", "Save 2D pressure slices as PPM images",
        cxxopts::value<bool>(o.is_slices_))(
        "slice-bin", "Save the slice mesh once and binary float32 pressures at each output",
        cxxopts::value<bool>(o.slice_bin_))(
        "slice-plane", "Slice plane: xy | xz | yz",
        cxxopts::value<std::string>(o.slice_plane_))(
        "slice-position", "Plane position (negative: domain middle)",
        cxxopts::value<float>(o.slice_position_))(
        "ppm-format", "PPM encoding of --is-slices images: p6 (binary, default) | p3 (text)",
        cxxopts::value<std::string>(o.ppm_format))(
        "recepteur", "File containing receiver positions",
        cxxopts::value<std::string>(o.recepteur_file_))(
        "quantize-bits", "Write quantized pressure snapshots with 8 or 16 bits (0 disables)",
        cxxopts::value<int>(o.quantize_bits))(
        "quantization-reference", "Also save the raw field from the same step for untimed validation",
        cxxopts::value<bool>(o.quantization_reference))(
        "rle-adaptive", "With --quantize-bits and --rle: write each snapshot "
        "with RLE only when it is smaller than the plain codes",
        cxxopts::value<bool>(o.rle_adaptive))(
        "rle", "Compress snapshots (every snap-time-interval steps) and "
        "sismograms with RLE",
        cxxopts::value<bool>(o.rle))(
        "sismos-rle-only", "Write standalone sismos.rle instead of sismos.bin "
        "in ad-hoc mode, without changing snapshot compression",
        cxxopts::value<bool>(o.sismos_rle_only))(
        "rle-folder", "Output folder for RLE files and ratios",
        cxxopts::value<std::string>(o.rle_folder));
  }
};
