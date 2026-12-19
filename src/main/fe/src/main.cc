//************************************************************************
//  SEM proxy application v.0.0.1
//
//  main.cpp: this main file is simply a driver
//************************************************************************

#include "sem_proxy.h"
#include "sem_proxy_options.h"

#include <fstream>
#include <iomanip>

time_point<steady_clock> startInitTime;

static void writeOptionalSeconds(std::ostream& output, std::optional<double> seconds)
{
  if (seconds)
    output << *seconds;
  else
    output << "null";
}

static void saveMetrics(const SemProxyMetrics& metrics)
{
  std::ofstream output("metrics.json");
  if (!output) throw std::runtime_error("Cannot open metrics.json");
  // Un rapport par essai ; une nouvelle simulation réinitialise Python à null.
  output << std::setprecision(17)
         << "{\n  \"simulation\": {\n"
         << "    \"outputs\": \"" << metrics.outputs << "\",\n"
         << "    \"execution_space\": \"" << metrics.execution_space << "\",\n"
         << "    \"node_count\": " << metrics.node_count << ",\n"
         << "    \"element_count\": " << metrics.element_count << ",\n"
         << "    \"order\": " << metrics.order << ",\n"
         << "    \"dt_seconds\": " << metrics.dt_seconds << ",\n"
         << "    \"sample_count\": " << metrics.sample_count << ",\n"
         << "    \"simulated_time_seconds\": " << metrics.simulated_time_seconds << ",\n"
         << "    \"snapshot_interval\": " << metrics.snapshot_interval << ",\n"
         << "    \"snapshot_count\": " << metrics.snapshot_count << ",\n"
         << "    \"receiver_count\": " << metrics.receiver_count << ",\n"
         << "    \"total_seconds\": " << metrics.total_seconds << ",\n"
         << "    \"phase_timers\": " << (metrics.phase_timers ? "true" : "false") << ",\n"
         << "    \"initialization_seconds\": ";
  const auto phase = [&metrics](double seconds) -> std::optional<double> {
    if (metrics.phase_timers) return seconds;
    return std::nullopt;
  };
  writeOptionalSeconds(output, phase(metrics.initialization_seconds));
  output << ",\n    \"compute_seconds\": ";
  writeOptionalSeconds(output, phase(metrics.compute_seconds));
  output << ",\n    \"snapshot_write_seconds\": ";
  writeOptionalSeconds(output, phase(metrics.snapshot_write_seconds));
  output << ",\n"
         << "    \"sismogram_write_seconds\": "
         << metrics.sismogram_write_seconds << ",\n"
         << "    \"mesh_write_seconds\": ";
  writeOptionalSeconds(output, phase(metrics.mesh_write_seconds));
  output << ",\n"
         << "    \"fsync_outputs\": " << (metrics.fsync_outputs ? "true" : "false") << ",\n"
         << "    \"snapshot_fsync_seconds\": ";
  writeOptionalSeconds(output, metrics.snapshot_fsync_seconds);
  output << ",\n    \"mesh_fsync_seconds\": ";
  writeOptionalSeconds(output, metrics.mesh_fsync_seconds);
  output << ",\n    \"sismogram_fsync_seconds\": ";
  writeOptionalSeconds(output, metrics.sismogram_fsync_seconds);
  output << ",\n"
         << "    \"mesh_mb\": " << metrics.mesh_mb << ",\n"
         << "    \"snapshot_mb\": " << metrics.snapshot_mb << ",\n"
         << "    \"sismogram_mb\": " << metrics.sismogram_mb << "\n"
         << "  },\n";
  if (!metrics.solver_step_seconds.empty())
  {
    output << "  \"solver_step_seconds\": [";
    for (std::size_t step = 0; step < metrics.solver_step_seconds.size(); ++step)
    {
      if (step) output << ',';
      output << metrics.solver_step_seconds[step];
    }
    output << "],\n";
  }
  output << R"json(  "ad_hoc": {
    "statistics": {
      "snapshots": {"read_seconds": null, "analysis_seconds": null},
      "sismograms": {"read_seconds": null, "analysis_seconds": null},
      "output_file": {"write_seconds": null, "fsync_seconds": null, "size_mb": null}
    },
    "visualization": {
      "snapshots": {"read_seconds": null, "preparation_seconds": null, "render_seconds": null},
      "sismograms": {"read_seconds": null, "preparation_seconds": null, "render_seconds": null}
    }
  },
  "in_situ": )json";
  if (metrics.in_situ)
  {
    output << "{\n"
           << "    \"snapshots\": {\"analysis_seconds\": "
           << metrics.snapshot_analysis_seconds;
    if (metrics.histogram_count)
      output << ", \"histogram_seconds\": " << metrics.histogram_seconds
             << ", \"histogram_count\": " << metrics.histogram_count;
    output << "},\n"
           << "    \"sismograms\": {\"analysis_seconds\": "
           << metrics.sismogram_analysis_seconds << "},\n"
           << "    \"output_file\": {\"write_seconds\": "
           << metrics.statistics_write_seconds << ", \"fsync_seconds\": ";
    writeOptionalSeconds(output, metrics.statistics_fsync_seconds);
    output << ", \"size_mb\": "
           << metrics.statistics_mb << "}\n"
           << "  }";
  }
  else
  {
    output << "null";
  }
  output << ",\n  \"extrema_comparison\": ";
  if (metrics.extrema_backend.empty()) output << "null";
  else
    output << "{\"backend\": \"" << metrics.extrema_backend
           << "\", \"execution_space\": \"" << metrics.execution_space
           << "\", \"calls\": " << metrics.extrema_calls
           << ", \"prepare_seconds\": " << metrics.extrema_prepare_seconds
           << ", \"compute_seconds\": " << metrics.extrema_compute_seconds
           << ", \"result_seconds\": " << metrics.extrema_result_seconds
           << ", \"total_seconds\": " << metrics.extrema_total_seconds
           << ", \"input_bytes\": " << metrics.extrema_input_bytes
           << ", \"result_bytes\": " << metrics.extrema_result_bytes << "}";
  output << ",\n  \"rle\": ";
  if (!metrics.rle) output << "null";
  else
    output << "{\"snapshot_count\": " << metrics.rle_snapshot_count
           << ", \"copy_seconds\": " << metrics.rle_copy_seconds
           << ", \"encode_seconds\": " << metrics.rle_encode_seconds
           << ", \"write_seconds\": " << metrics.rle_write_seconds
           << ", \"snapshot_raw_mb\": " << metrics.rle_snapshot_raw_mb
           << ", \"snapshot_mb\": " << metrics.rle_snapshot_mb
           << ", \"sismogram_prepare_seconds\": "
           << metrics.rle_sismogram_prepare_seconds
           << ", \"sismogram_encode_seconds\": "
           << metrics.rle_sismogram_encode_seconds
           << ", \"sismogram_write_seconds\": "
           << metrics.rle_sismogram_write_seconds
           << ", \"sismogram_header_bytes\": " << metrics.rle_sismogram_header_bytes
           << ", \"sismogram_raw_file_mb\": " << metrics.rle_sismogram_raw_file_mb
           << ", \"sismogram_raw_mb\": " << metrics.rle_sismogram_raw_mb
           << ", \"sismogram_mb\": " << metrics.rle_sismogram_mb << "}";
  if (metrics.peak_pressure)
    output << ",\n  \"peak_pressure\": {\"update_seconds\": " << metrics.peak_update_seconds
           << ", \"host_copy_seconds\": " << metrics.peak_host_copy_seconds
           << ", \"write_seconds\": " << metrics.peak_write_seconds
           << ", \"field_bytes\": " << metrics.peak_field_bytes
           << ", \"host_buffer_bytes\": " << metrics.peak_host_buffer_bytes
           << ", \"mesh_bytes\": " << metrics.peak_mesh_bytes << '}';
  if (metrics.slice_count)
  {
    output << ",\n  \"binary_slices\": {\"plane\": \"" << metrics.slice_plane
           << "\", \"position\": " << metrics.slice_position
           << ", \"node_count\": " << metrics.slice_node_count
           << ", \"slice_count\": " << metrics.slice_count
           << ", \"extraction_seconds\": " << metrics.slice_extraction_seconds
           << ", \"write_seconds\": " << metrics.slice_write_seconds
           << ", \"fsync_seconds\": ";
    writeOptionalSeconds(output, metrics.slice_fsync_seconds);
    output << ", \"size_mb\": " << metrics.slice_mb << "}";
  }
  if (metrics.ppm_count)
  {
    output << ",\n  \"ppm\": {\"frames\": " << metrics.ppm_count
           << ", \"position\": " << metrics.ppm_position
           << ", \"extraction_seconds\": " << metrics.ppm_extraction_seconds
           << ", \"render_seconds\": " << metrics.ppm_render_seconds
           << ", \"write_seconds\": " << metrics.ppm_write_seconds
           << ", \"size_bytes\": " << metrics.ppm_bytes
           << ", \"fsync_seconds\": ";
    writeOptionalSeconds(output, metrics.ppm_fsync_seconds);
    output << '}';
  }
  if (metrics.quantize_bits != 0)
    output << ",\n  \"quantization\": {\"bits\": " << metrics.quantize_bits
           << ", \"rle\": " << (metrics.quantized_rle ? "true" : "false")
           << ", \"snapshot_count\": " << metrics.quantized_snapshot_count
           << ", \"quantize_seconds\": " << metrics.quantize_seconds
           << ", \"rle_encode_seconds\": " << metrics.quantized_rle_seconds
           << ", \"snapshot_bytes\": " << metrics.quantized_snapshot_bytes
           << ", \"rle_adaptive\": " << (metrics.rle_adaptive ? "true" : "false")
           << ", \"rle_used_count\": " << metrics.rle_used_count << "}";
  output << "\n}\n";
  output.close();
  if (!output) throw std::runtime_error("Cannot write metrics.json");
}

static double compute(SEMproxy &semsim, bool phaseTimers)
{
  cout << "\n+================================= " << endl;
  cout << "| Running SEM Application ...      " << endl;
  cout << "+================================= \n" << endl;

#if defined(USE_KOKKOS) && defined(ENABLE_CUDA)
  Kokkos::fence("SEMproxy initialization");
#endif
  const auto startRunTime = phaseTimers ? steady_clock::now() : time_point<steady_clock>{};
  const double initializationSeconds = phaseTimers
      ? duration<double>(startRunTime - startInitTime).count() : 0;
  semsim.run();

  cout << "\n+================================= " << endl;
  cout << "| SEM Application Finished.       " << endl;
  cout << "+================================= \n" << endl;

  // print timing information
  if (phaseTimers)
  {
    cout << "Elapsed Initial Time : " << initializationSeconds << " seconds." << endl;
    cout << "Elapsed Run Time : "
         << duration<double>(steady_clock::now() - startRunTime).count() << " seconds." << endl;
  }
  return initializationSeconds;
}

int main(int argc, char *argv[])
{
  startInitTime = steady_clock::now();
  SemProxyMetrics metrics;

#ifdef USE_KOKKOS
  // Keep caller-defined affinity settings, including those used for scaling runs.
  setenv("OMP_PROC_BIND", "spread", 0);
  setenv("OMP_PLACES", "threads", 0);
  Kokkos::initialize(argc, argv);
  {
#endif

    cxxopts::Options options("SEM Proxy", "Runs the SEM simulation.");
    options.allow_unrecognised_options();  // lets Kokkos flags pass

    options.add_options()("h,help", "Print help message");

    SemProxyOptions opt;
    SemProxyOptions::bind_cli(options, opt);

    auto result = options.parse(argc, argv);

#ifdef USE_KOKKOS
    // Report the initialized backend and host pool, rather than requested values.
    std::cout << "Kokkos execution space: " << Kokkos::DefaultExecutionSpace::name() << std::endl;
    std::cout << "Kokkos host threads: " << Kokkos::DefaultHostExecutionSpace().concurrency() << std::endl;
#endif

    if (result.count("help"))
    {
      std::cout << options.help() << std::endl;
#ifdef USE_KOKKOS
      Kokkos::finalize();
#endif
      return 0;
    }

    try
    {
      opt.validate();
      cout << "+==================================+" << endl;
      cout << "| Initializing SEM Application ... |" << endl;
      cout << "+==================================+\n" << endl;

      SEMproxy semsim(opt);
      const double initializationSeconds = compute(semsim, !opt.no_phase_timers);
      metrics = semsim.getMetrics();
      metrics.initialization_seconds = initializationSeconds;
    }
    catch (const std::exception &e)
    {
      std::cerr << "SEM proxy: " << e.what() << "\n";
#ifdef USE_KOKKOS
      Kokkos::finalize();
#endif
      return 1;
    }

#ifdef USE_KOKKOS
  }
  Kokkos::finalize();
#endif

  // Arrêter le temps total avant l'écriture du rapport de mesure lui-même.
  metrics.total_seconds =
      duration<double>(steady_clock::now() - startInitTime).count();
  saveMetrics(metrics);
  cout << "Elapsed TotalExe Time : "
       << metrics.total_seconds << " seconds.\n"
       << endl;
  return (0);
}
