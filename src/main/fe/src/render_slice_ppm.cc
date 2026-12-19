#include "ppm_writer.h"

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static double elapsed(Clock::time_point from, Clock::time_point to)
{
  return std::chrono::duration<double>(to - from).count();
}

static std::vector<float> readFloats(const fs::path& path)
{
  const auto bytes = fs::file_size(path);
  if (!bytes || bytes % sizeof(float))
    throw std::runtime_error("Invalid float32 file: " + path.string());
  std::vector<float> values(bytes / sizeof(float));
  std::ifstream input(path, std::ios::binary);
  if (!input.read(reinterpret_cast<char*>(values.data()), bytes))
    throw std::runtime_error("Cannot read " + path.string());
  return values;
}

int main(int argc, char** argv)
{
  if (argc != 3 && !(argc == 4 && std::string(argv[3]) == "--fsync-outputs"))
  {
    std::cerr << "Usage: render_slice_ppm SLICE_DIR IMAGE_DIR [--fsync-outputs]\n";
    return 2;
  }
  try
  {
    const fs::path input = argv[1], output = argv[2];
    const bool persist = argc == 4;
    std::map<int, fs::path> fields;
    const std::string prefix = "slice_";
    for (const auto& entry : fs::directory_iterator(input))
    {
      const auto path = entry.path();
      if (path.extension() != ".bin" || path.filename() == "slice_mesh.bin") continue;
      const auto stem = path.stem().string();
      if (!entry.is_regular_file() || stem.compare(0, prefix.size(), prefix) != 0)
        throw std::runtime_error("Unexpected binary file: " + path.string());
      const auto index = stem.substr(prefix.size());
      if (index.empty() || index.find_first_not_of("0123456789") != std::string::npos ||
          !fields.emplace(std::stoi(index), path).second)
        throw std::runtime_error("Invalid or duplicate slice index: " + path.string());
    }
    if (fields.empty()) throw std::runtime_error("No binary slice fields found");
    if (!fs::create_directory(output))
      throw std::runtime_error("Image directory already exists: " + output.string());

    auto start = Clock::now();
    const auto coords = readFloats(input / "slice_mesh.bin");
    double read_seconds = elapsed(start, Clock::now());
    start = Clock::now();
    if (coords.size() % 3) throw std::runtime_error("Expected XYZ coordinates");
    const float z = coords[2];
    std::vector<SliceNode> nodes(coords.size() / 3);
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
      if (!std::isfinite(coords[3 * i]) || !std::isfinite(coords[3 * i + 1]) ||
          !std::isfinite(coords[3 * i + 2]) || coords[3 * i + 2] != z)
        throw std::runtime_error("Expected a finite XY plane in slice_mesh.bin");
      nodes[i] = {coords[3 * i], coords[3 * i + 1], 0};
    }
    double render_seconds = elapsed(start, Clock::now()), write_seconds = 0, fsync_seconds = 0;
    std::uintmax_t image_bytes = 0;
    for (const auto& [step, field] : fields)
    {
      start = Clock::now();
      auto pressure = readFloats(field);
      read_seconds += elapsed(start, Clock::now());
      start = Clock::now();
      if (pressure.size() != nodes.size())
        throw std::runtime_error("Pressure count differs from the slice mesh: " + field.string());
      for (std::size_t i = 0; i < nodes.size(); ++i)
      {
        if (!std::isfinite(pressure[i]))
          throw std::runtime_error("Nonfinite pressure: " + field.string());
        nodes[i].pressure = pressure[i];
      }
      const auto path = output / ("slice_" + std::to_string(step) + ".ppm");
      render_seconds += elapsed(start, Clock::now());
      const auto timing = writeSlicePPM(path.string(), nodes, 512, 512, true, persist);
      render_seconds += timing.render_seconds;
      write_seconds += timing.write_seconds;
      fsync_seconds += timing.fsync_seconds;
      image_bytes += fs::file_size(path);
    }
    std::cout << std::setprecision(17)
              << "{\"frames\":" << fields.size() << ",\"position\":" << z
              << ",\"read_seconds\":" << read_seconds << ",\"render_seconds\":" << render_seconds
              << ",\"write_seconds\":" << write_seconds << ",\"fsync_seconds\":";
    if (persist) std::cout << fsync_seconds;
    else std::cout << "null";
    std::cout << ",\"size_bytes\":" << image_bytes << "}\n";
  }
  catch (const std::exception& e)
  {
    std::cerr << "render_slice_ppm: " << e.what() << '\n';
    return 1;
  }
}
