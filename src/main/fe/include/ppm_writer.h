#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

struct RGB { uint8_t r, g, b; };

struct SliceNode { float u, v, pressure; };

struct PpmTiming
{
  double render_seconds = 0;
  double write_seconds = 0;
  double fsync_seconds = 0;
};

// Coolwarm : bleu → blanc → rouge, t ∈ [0,1]
inline RGB coolwarm(float t)
{
  if (t < 0.f) t = 0.f;
  if (t > 1.f) t = 1.f;
  float r, g, b;
  if (t < 0.5f) {
    float s = t / 0.5f;
    r = 0.23f + s * 0.77f;
    g = 0.30f + s * 0.70f;
    b = 0.75f + s * 0.25f;
  } else {
    float s = (t - 0.5f) / 0.5f;
    r = 1.0f;
    g = 1.0f - s * 0.70f;
    b = 1.0f - s * 0.75f;
  }
  return {uint8_t(r * 255), uint8_t(g * 255), uint8_t(b * 255)};
}

namespace ppm_detail {

// Sorted, de-duplicated coordinates (the nodes of a Cartesian slice lie on a grid).
inline std::vector<float> uniqueSorted(std::vector<float> x, float tol)
{
  std::sort(x.begin(), x.end());
  std::vector<float> out;
  for (float c : x)
    if (out.empty() || c - out.back() > tol) out.push_back(c);
  return out;
}

// Index of the grid line closest to c.
inline int nearestIndex(const std::vector<float>& axis, float c)
{
  auto it = std::lower_bound(axis.begin(), axis.end(), c);
  if (it == axis.begin()) return 0;
  if (it == axis.end()) return int(axis.size()) - 1;
  return (c - *(it - 1) <= *it - c) ? int(it - axis.begin()) - 1 : int(it - axis.begin());
}

// Cell [i, i+1] containing c and the position t in [0,1] inside it.
inline void bracket(const std::vector<float>& axis, float c, int& i, float& t)
{
  const int last = int(axis.size()) - 2;
  i = int(std::upper_bound(axis.begin(), axis.end(), c) - axis.begin()) - 1;
  i = std::min(std::max(i, 0), last);
  t = (c - axis[i]) / (axis[i + 1] - axis[i]);
  t = std::min(std::max(t, 0.f), 1.f);
}

// Appends the decimal text of a byte (0..255) without iostream formatting.
inline void appendByte(std::string& s, uint8_t v)
{
  if (v >= 100) s += char('0' + v / 100);
  if (v >= 10) s += char('0' + (v / 10) % 10);
  s += char('0' + v % 10);
}

}  // namespace ppm_detail

// Writes a PPM image of a 2D slice: binary P6 (default) or text P3.
// Nodes are assumed to form a regular
// Cartesian grid (u,v). Each pixel is bilinearly interpolated from the four
// surrounding nodes; a grid lookup replaces the former search over all nodes,
// so the cost is O(pixels + nodes) instead of O(pixels * nodes).
// If the nodes do not form a full grid, the nearest node is used (slow path).
inline PpmTiming writeSlicePPM(const std::string& path,
                               const std::vector<SliceNode>& nodes,
                               int width, int height, bool binary = true, bool persist = false)
{
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  if (nodes.empty() || width <= 0 || height <= 0)
    throw std::invalid_argument("Expected a nonempty slice and positive image dimensions");
  float umin = nodes[0].u, umax = umin;
  float vmin = nodes[0].v, vmax = vmin;
  float pmin = nodes[0].pressure, pmax = pmin;
  for (const auto& n : nodes) {
    umin = std::min(umin, n.u); umax = std::max(umax, n.u);
    vmin = std::min(vmin, n.v); vmax = std::max(vmax, n.v);
    pmin = std::min(pmin, n.pressure); pmax = std::max(pmax, n.pressure);
  }
  const float du = umax - umin, dv = vmax - vmin;
  float maxAbs = std::max(std::abs(pmin), std::abs(pmax));
  if (maxAbs == 0.f) maxAbs = 1.f;

  // Grid lines along each axis and pressure stored per grid point.
  std::vector<float> us, vs;
  {
    std::vector<float> u, v;
    for (const auto& n : nodes) { u.push_back(n.u); v.push_back(n.v); }
    us = ppm_detail::uniqueSorted(u, 1e-5f * du);
    vs = ppm_detail::uniqueSorted(v, 1e-5f * dv);
  }
  const int nu = int(us.size()), nv = int(vs.size());
  const bool isGrid = nu >= 2 && nv >= 2 && size_t(nu) * nv == nodes.size();
  std::vector<float> grid(size_t(nu) * nv, 0.f);
  if (isGrid)
    for (const auto& n : nodes)
      grid[size_t(ppm_detail::nearestIndex(vs, n.v)) * nu +
           ppm_detail::nearestIndex(us, n.u)] = n.pressure;

  std::vector<RGB> image(size_t(width) * height);
  for (int row = 0; row < height; ++row) {
    const float vp = vmax - (row + 0.5f) * dv / height;
    for (int col = 0; col < width; ++col) {
      const float up = umin + (col + 0.5f) * du / width;
      float p = 0.f;
      if (isGrid) {
        int i, j; float tu, tv;
        ppm_detail::bracket(us, up, i, tu);
        ppm_detail::bracket(vs, vp, j, tv);
        const float p00 = grid[size_t(j) * nu + i],     p10 = grid[size_t(j) * nu + i + 1];
        const float p01 = grid[size_t(j + 1) * nu + i], p11 = grid[size_t(j + 1) * nu + i + 1];
        p = (1 - tv) * ((1 - tu) * p00 + tu * p10) + tv * ((1 - tu) * p01 + tu * p11);
      } else {
        float best = 1e30f;
        for (const auto& n : nodes) {
          const float d2 = (n.u - up) * (n.u - up) + (n.v - vp) * (n.v - vp);
          if (d2 < best) { best = d2; p = n.pressure; }
        }
      }
      image[size_t(row) * width + col] = coolwarm((p + maxAbs) / (2.f * maxAbs));
    }
  }

  const auto rendered = Clock::now();
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("Cannot open " + path);
  if (binary)
  {
    // P6: three raw bytes per pixel.
    out << "P6\n" << width << " " << height << "\n255\n";
    out.write(reinterpret_cast<const char*>(image.data()), image.size() * 3);
  }
  else
  {
    // P3: the same pixels as decimal text, one image row per line.
    out << "P3\n" << width << " " << height << "\n255\n";
    std::string line;
    line.reserve(size_t(width) * 12);
    for (int row = 0; row < height; ++row)
    {
      line.clear();
      for (int col = 0; col < width; ++col)
      {
        const RGB& c = image[size_t(row) * width + col];
        ppm_detail::appendByte(line, c.r); line += ' ';
        ppm_detail::appendByte(line, c.g); line += ' ';
        ppm_detail::appendByte(line, c.b); line += ' ';
      }
      line += '\n';
      out.write(line.data(), line.size());
    }
  }
  out.close();
  if (!out) throw std::runtime_error("Cannot write " + path);
  const auto written = Clock::now();
  PpmTiming timing{std::chrono::duration<double>(rendered - start).count(),
                   std::chrono::duration<double>(written - rendered).count(), 0};
  if (persist)
  {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd < 0)
      throw std::system_error(errno, std::generic_category(), "Cannot open for fsync: " + path);
    int status;
    do
    {
      status = ::fsync(fd);
    } while (status < 0 && errno == EINTR);
    const int sync_error = status < 0 ? errno : 0;
    const int closed = ::close(fd);
    if (sync_error)
      throw std::system_error(sync_error, std::generic_category(), "Cannot fsync " + path);
    if (closed < 0)
      throw std::system_error(errno, std::generic_category(), "Cannot close " + path);
    timing.fsync_seconds = std::chrono::duration<double>(Clock::now() - written).count();
  }
  return timing;
}
