#pragma once

#include <data_type.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <chrono>
#include <stdexcept>
#include <vector>

// Extrema over all nodes of one pressure-field time buffer.
struct PressureExtrema
{
  double minimum_pressure;
  double maximum_pressure;
  double maximum_absolute_pressure;
};

template <class PressureArray>
inline void validatePressureField(const PressureArray& pressure, int timeIndex)
{
  // timeIndex selects a stored time buffer, not the simulation step number.
  if (pressure.extent(0) == 0)
    throw std::invalid_argument("Pressure field must contain at least one node");
  if (timeIndex < 0 ||
      static_cast<std::size_t>(timeIndex) >= pressure.extent(1))
    throw std::invalid_argument("Pressure time index is out of range");
}

struct PressureHistogram
{
  std::vector<std::size_t> counts;
  std::size_t below = 0;
  std::size_t above = 0;
};

// Edges are validated once at startup. The caller synchronizes the pressure field.
template <class PressureArray>
inline PressureHistogram computePressureHistogramCPU(const PressureArray& pressure,
                                                      int timeIndex,
                                                      const std::vector<double>& edges)
{
  validatePressureField(pressure, timeIndex);
  PressureHistogram result;
  result.counts.resize(edges.size() - 1);
  for (std::size_t node = 0; node < pressure.extent(0); ++node)
  {
    const double value = pressure(node, timeIndex);
    if (!std::isfinite(value))
      throw std::invalid_argument("Pressure must be finite");
    if (value < edges.front())
      ++result.below;
    else if (value > edges.back())
      ++result.above;
    else
    {
      // NumPy uses [left, right) and includes the right edge of the final bin.
      const auto first = edges.begin() + 1;
      const auto next = std::upper_bound(first, edges.end() - 1, value);
      ++result.counts[next - first];
    }
  }
  return result;
}

// The caller has validated the field and synchronized host access.
template <class PressureArray>
inline PressureExtrema scanPressureExtremaCPU(const PressureArray& pressure,
                                              int timeIndex)
{
  // Start from an actual value: the field may be entirely positive or negative.
  double minimum = pressure(0, timeIndex);
  double maximum = minimum;
  for (std::size_t node = 0; node < pressure.extent(0); ++node)
    {
      const double value = pressure(node, timeIndex);
      if (!std::isfinite(value))
        throw std::invalid_argument("Pressure must be finite");
      minimum = std::min(minimum, value);
      maximum = std::max(maximum, value);
    }
  // The largest absolute value is one of the two extrema; no extra scan is needed.
  return {minimum, maximum, std::max(std::abs(minimum), std::abs(maximum))};
}

template <class PressureArray>
inline PressureExtrema computePressureExtremaCPU(const PressureArray& pressure,
                                                 int timeIndex)
{
  validatePressureField(pressure, timeIndex);
#ifdef USE_KOKKOS
  Kokkos::fence();  // Wait for pending kernels before accessing pressure on the host.
#endif
  return scanPressureExtremaCPU(pressure, timeIndex);
}

#ifdef USE_KOKKOS
// A single result avoids the host staging used by Kokkos combined reducers.
struct PressureExtremaReduction
{
  struct value_type
  {
    double minimum, maximum;
    int all_finite;
  };

  arrayReal field;
  int time_index;

  PROXY_HOST_DEVICE
  void init(value_type& state) const
  {
    state.minimum = Kokkos::reduction_identity<double>::min();
    state.maximum = Kokkos::reduction_identity<double>::max();
    state.all_finite = 1;
  }

  PROXY_HOST_DEVICE
  void join(value_type& dst, const value_type& src) const
  {
    if (src.minimum < dst.minimum) dst.minimum = src.minimum;
    if (src.maximum > dst.maximum) dst.maximum = src.maximum;
    dst.all_finite &= src.all_finite;
  }

  PROXY_HOST_DEVICE
  void operator()(std::size_t node, value_type& state) const
  {
    const double value = field(node, time_index);
    if (!Kokkos::isfinite(value))
    {
      state.all_finite = 0;
      return;
    }
    if (value < state.minimum) state.minimum = value;
    if (value > state.maximum) state.maximum = value;
  }
};

inline PressureExtrema finalizePressureExtrema(const PressureExtremaReduction::value_type& state)
{
  if (!state.all_finite)
    throw std::invalid_argument("Pressure must be finite");
  return {state.minimum, state.maximum,
          std::max(std::abs(state.minimum), std::abs(state.maximum))};
}

inline PressureExtrema computePressureExtremaKokkos(const arrayReal& pressure,
                                                    int timeIndex)
{
  validatePressureField(pressure, timeIndex);
  PressureExtremaReduction::value_type state;
  Kokkos::parallel_reduce(
      "PressureExtrema",
      Kokkos::RangePolicy<Kokkos::IndexType<std::size_t>>(0, pressure.extent(0)),
      PressureExtremaReduction{pressure, timeIndex}, state);
  Kokkos::fence();
  return finalizePressureExtrema(state);
}

// Experimental timings are independent of the full snapshot-analysis timer.
struct MeasuredExtrema
{
  PressureExtrema values{};
  double prepare_seconds = 0, compute_seconds = 0, result_seconds = 0, total_seconds = 0;
  std::size_t input_bytes = 0, result_bytes = 0;
};

class PressureExtremaWorkspace
{
#ifdef ENABLE_CUDA
  // Keep the measured result on the GPU even when the field uses unified memory.
  using Space = Kokkos::CudaSpace;
#else
  using Space = Kokkos::DefaultExecutionSpace::memory_space;
#endif
  using State = PressureExtremaReduction::value_type;
  Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::HostSpace> host_field_;
  Kokkos::View<State, Space> device_extrema_;
  Kokkos::View<State, Kokkos::HostSpace> host_extrema_;
  bool on_cpu_;

 public:
  PressureExtremaWorkspace(std::size_t nodes, bool on_cpu) : on_cpu_(on_cpu)
  {
    // Allocate once before the time loop, never inside the measured block.
    if (on_cpu_)
      host_field_ = decltype(host_field_)("extrema_host_field", nodes, 1);
    else
    {
      device_extrema_ = decltype(device_extrema_)("extrema_device_result");
      host_extrema_ = decltype(host_extrema_)("extrema_host_result");
    }
  }

  MeasuredExtrema measure(const arrayReal& pressure, int time_index)
  {
    validatePressureField(pressure, time_index);
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](auto start) {
      return std::chrono::duration<double>(Clock::now() - start).count();
    };
    // Exclude outstanding physics kernels from this statistical measurement.
    Kokkos::fence();
    const auto total_start = Clock::now();
    MeasuredExtrema result;
    if (on_cpu_)
    {
      const auto prepare_start = Clock::now();
      Kokkos::deep_copy(Kokkos::subview(host_field_, Kokkos::ALL(), 0),
                        Kokkos::subview(pressure, Kokkos::ALL(), time_index));
      Kokkos::fence();
      result.prepare_seconds = seconds(prepare_start);
      result.input_bytes = pressure.extent(0) * sizeof(float);
      const auto compute_start = Clock::now();
      result.values = scanPressureExtremaCPU(host_field_, 0);
      result.compute_seconds = seconds(compute_start);
    }
    else
    {
      const auto compute_start = Clock::now();
      Kokkos::parallel_reduce(
          "MeasuredPressureExtrema",
          Kokkos::RangePolicy<Kokkos::IndexType<std::size_t>>(0, pressure.extent(0)),
          PressureExtremaReduction{pressure, time_index}, device_extrema_);
      Kokkos::fence();
      result.compute_seconds = seconds(compute_start);
      const auto result_start = Clock::now();
      Kokkos::deep_copy(host_extrema_, device_extrema_);
      Kokkos::fence();
      result.values = finalizePressureExtrema(host_extrema_());
      result.result_seconds = seconds(result_start);
      result.result_bytes = sizeof(State);  // Include any padding in the copied object.
    }
    result.total_seconds = seconds(total_start);
    return result;
  }
};
#endif

struct PressureMeanVariance
{
  double mean_pressure;
  double pressure_variance;
};

// Constant-size state, reusable for field nodes or successive receiver samples.
struct WelfordState
{
  std::size_t count;
  double mean;
  double m2;  // Corrected sum of squared deviations; population variance is m2/count.
  bool all_finite;

  PROXY_HOST_DEVICE
  WelfordState() : count(0), mean(0), m2(0), all_finite(true) {}

  PROXY_HOST_DEVICE
  void update(double value)
  {
#ifdef USE_KOKKOS
    const bool finite = Kokkos::isfinite(value);
#else
    const bool finite = std::isfinite(value);
#endif
    // Record invalid input instead of throwing from code that can run on a GPU.
    if (!finite)
    {
      all_finite = false;
      return;
    }

    ++count;
    const double delta = value - mean;
    mean += delta / static_cast<double>(count);
    m2 += delta * (value - mean);
  }

  PROXY_HOST_DEVICE
  void merge(const WelfordState& other)
  {
    const bool finite = all_finite && other.all_finite;
    // An empty state is the reduction identity; retain any invalid-input flag.
    if (other.count == 0)
    {
      all_finite = finite;
      return;
    }
    if (count == 0)
    {
      *this = other;
      all_finite = finite;
      return;
    }

    const std::size_t combined_count = count + other.count;
    const double delta = other.mean - mean;
    const double other_weight =
        static_cast<double>(other.count) / static_cast<double>(combined_count);
    // Account for the different group means when combining partial variances.
    m2 += other.m2 + delta * delta * static_cast<double>(count) * other_weight;
    mean += delta * other_weight;
    count = combined_count;
    all_finite = finite;
  }
};

// Host-side validation and final division, matching NumPy's ddof=0 convention.
inline PressureMeanVariance finalizePressureMeanVariance(const WelfordState& state)
{
  if (!state.all_finite)
    throw std::invalid_argument("Pressure must be finite");
  if (state.count == 0)
    throw std::invalid_argument("No pressure samples have been received");
  return {state.mean, state.m2 / static_cast<double>(state.count)};
}

inline PressureMeanVariance computePressureMeanVarianceCPU(const arrayReal& pressure,
                                                         int timeIndex)
{
  validatePressureField(pressure, timeIndex);
#ifdef USE_KOKKOS
  Kokkos::fence();  // Complete pending kernels before traversing the field on the host.
#endif
  WelfordState state;
  for (std::size_t node = 0; node < pressure.extent(0); ++node)
    state.update(pressure(node, timeIndex));
  return finalizePressureMeanVariance(state);
}

#ifdef USE_KOKKOS
// Custom reduction: each worker updates a local state, then Kokkos joins the states.
struct PressureWelfordReduction
{
  using value_type = WelfordState;

  arrayReal field;
  int time_index;

  PROXY_HOST_DEVICE
  void init(value_type& state) const { state = value_type(); }

  PROXY_HOST_DEVICE
  void join(value_type& destination, const value_type& source) const
  {
    destination.merge(source);
  }

  PROXY_HOST_DEVICE
  void operator()(const std::size_t node, value_type& state) const
  {
    state.update(field(node, time_index));
  }
};

inline PressureMeanVariance computePressureMeanVarianceKokkos(const arrayReal& pressure,
                                                            int timeIndex)
{
  validatePressureField(pressure, timeIndex);
  WelfordState state;
  Kokkos::parallel_reduce(
      "PressureMeanVariance",
      Kokkos::RangePolicy<Kokkos::IndexType<std::size_t>>(0, pressure.extent(0)),
      PressureWelfordReduction{pressure, timeIndex}, state);
  Kokkos::fence();  // Validate and finalize the reduced state on the host.
  return finalizePressureMeanVariance(state);
}
#endif  // USE_KOKKOS
