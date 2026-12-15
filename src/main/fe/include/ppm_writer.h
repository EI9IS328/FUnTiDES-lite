#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

struct RGB { uint8_t r, g, b; };

struct SliceNode { float u, v, pressure; };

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

// Écrit une image PPM P6 depuis les nœuds d'une slice
inline void writeSlicePPM(const std::string& path,
                          const std::vector<SliceNode>& nodes,
                          int width, int height)
{
  float umin = nodes[0].u, umax = umin;
  float vmin = nodes[0].v, vmax = vmin;
  float pmin = nodes[0].pressure, pmax = pmin;
  for (const auto& n : nodes) {
    if (n.u < umin) umin = n.u; if (n.u > umax) umax = n.u;
    if (n.v < vmin) vmin = n.v; if (n.v > vmax) vmax = n.v;
    if (n.pressure < pmin) pmin = n.pressure;
    if (n.pressure > pmax) pmax = n.pressure;
  }
  float du = umax - umin, dv = vmax - vmin;
  float maxAbs = std::max(std::abs(pmin), std::abs(pmax));
  if (maxAbs == 0.f) maxAbs = 1.f;

  std::vector<RGB> image(width * height);
  for (int row = 0; row < height; ++row) {
    float vp = vmax - (row + 0.5f) * dv / height;
    for (int col = 0; col < width; ++col) {
      float up = umin + (col + 0.5f) * du / width;
      float best_d2 = 1e30f, best_p = 0.f;
      for (const auto& n : nodes) {
        float d2 = (n.u - up) * (n.u - up) + (n.v - vp) * (n.v - vp);
        if (d2 < best_d2) { best_d2 = d2; best_p = n.pressure; }
      }
      image[row * width + col] = coolwarm((best_p + maxAbs) / (2.f * maxAbs));
    }
  }

  std::ofstream out(path, std::ios::binary);
  out << "P6\n" << width << " " << height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.data()), image.size() * 3);
}
