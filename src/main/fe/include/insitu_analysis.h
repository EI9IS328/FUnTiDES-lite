#pragma once

/**
 * @file insitu_analysis.h
 * @brief In-situ analyses computed while the simulation runs (no file is read).
 *
 * Two analyses, both with a memory that does NOT grow with the number of time
 * steps (streaming):
 *
 *  1. Moments : min, max, mean, variance, skewness, kurtosis, energy, ...
 *     accumulated with Welford's algorithm (extended to moments 3 and 4 by
 *     Pébay). The accumulator is MERGEABLE (Chan et al.), which is what makes
 *     it usable
 *       - in a Kokkos::parallel_reduce on the GPU (each thread accumulates a
 *         chunk, partial results are merged), and
 *       - across MPI ranks (one MPI_Allreduce with the same merge as operator).
 *
 *  2. StreamingPOD : proper orthogonal decomposition (uncentered PCA) of the
 *     sequence of snapshots, by incremental SVD (Brand 2002, Levy &
 *     Lindenbaum 2000). Memory = N x (rank+1) floats, whatever the number of
 *     snapshots. It is an APPROXIMATION of the exact POD computed offline from
 *     all the snapshots (the offline version needs every snapshot at once):
 *     the error comes from the truncation to `rank` modes.
 *
 * The ad-hoc equivalents, used as the reference to validate these
 * implementations, are analysis/adhoc_histograms.py (statistics) and
 * analysis/adhoc_ml.py (POD); analysis/compare_insitu.py compares the outputs.
 *
 * Header-only. Needs a Kokkos build (USE_KOKKOS).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "data_type.h"

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

namespace insitu
{

// ---------------------------------------------------------------------------
// 1. Moments (Welford / Pébay / Chan)
// ---------------------------------------------------------------------------

/**
 * Running statistics of a set of values. M2, M3, M4 are the sums of the 2nd,
 * 3rd and 4th powers of the deviations from the running mean (NOT divided by
 * n). Populations (ddof = 0) are used, like numpy's var/mean in the ad-hoc
 * scripts.
 *
 * Why not E[X^2] - E[X]^2 ? On a long series the two terms are huge and nearly
 * equal: their difference loses all its significant digits (catastrophic
 * cancellation). Welford updates the deviation from the *current* mean instead.
 */
struct Moments
{
  double n = 0, mean = 0, M2 = 0, M3 = 0, M4 = 0;
  double min = 1e300, max = -1e300;  // sentinels (no infinities on device)
  double energy = 0;                 // sum of x^2
  double max_abs = 0;
  double min_nonzero_abs = 1e300;
  double n_zero = 0;

  /// Add one value (Welford update, extended to moments 3 and 4 by Pébay).
  KOKKOS_INLINE_FUNCTION void add(double x)
  {
    const double n1 = n;
    n += 1.0;
    const double d = x - mean;
    const double dn = d / n;
    const double dn2 = dn * dn;
    const double t1 = d * dn * n1;
    mean += dn;
    M4 += t1 * dn2 * (n * n - 3.0 * n + 3.0) + 6.0 * dn2 * M2 - 4.0 * dn * M3;
    M3 += t1 * dn * (n - 2.0) - 3.0 * dn * M2;
    M2 += t1;
    if (x < min) min = x;
    if (x > max) max = x;
    energy += x * x;
    const double a = x < 0 ? -x : x;
    if (a > max_abs) max_abs = a;
    if (x == 0.0)
      n_zero += 1.0;
    else if (a < min_nonzero_abs)
      min_nonzero_abs = a;
  }

  /// Merge another accumulator (parallel formulas of Chan et al. / Pébay).
  /// This is the operator used by parallel_reduce (threads) and would be the
  /// one used by MPI_Allreduce (ranks).
  KOKKOS_INLINE_FUNCTION void merge(const Moments& o)
  {
    if (o.n == 0.0) return;
    if (n == 0.0)
    {
      *this = o;
      return;
    }
    const double na = n, nb = o.n, nn = na + nb;
    const double d = o.mean - mean;
    const double d2 = d * d;
    const double M2n = M2 + o.M2 + d2 * na * nb / nn;
    const double M3n = M3 + o.M3 + d * d2 * na * nb * (na - nb) / (nn * nn) +
                       3.0 * d * (na * o.M2 - nb * M2) / nn;
    const double M4n =
        M4 + o.M4 +
        d2 * d2 * na * nb * (na * na - na * nb + nb * nb) / (nn * nn * nn) +
        6.0 * d2 * (na * na * o.M2 + nb * nb * M2) / (nn * nn) +
        4.0 * d * (na * o.M3 - nb * M3) / nn;
    mean += d * nb / nn;
    M2 = M2n;
    M3 = M3n;
    M4 = M4n;
    n = nn;
    if (o.min < min) min = o.min;
    if (o.max > max) max = o.max;
    if (o.max_abs > max_abs) max_abs = o.max_abs;
    if (o.min_nonzero_abs < min_nonzero_abs)
      min_nonzero_abs = o.min_nonzero_abs;
    energy += o.energy;
    n_zero += o.n_zero;
  }

  double variance() const { return n > 0 ? M2 / n : 0.0; }
  double skewness() const
  {
    const double v = variance();
    return v > 0 ? (M3 / n) / std::pow(v, 1.5) : 0.0;
  }
  double kurtosis_excess() const
  {
    const double v = variance();
    return v > 0 ? (M4 / n) / (v * v) - 3.0 : 0.0;
  }
  double rms() const { return n > 0 ? std::sqrt(energy / n) : 0.0; }
  double min_nz() const
  {
    return min_nonzero_abs > 1e299 ? 0.0 : min_nonzero_abs;
  }
};

/// Same column names (and order) as STAT_COLS in analysis/adhoc_histograms.py.
inline const char* statsCsvColumns()
{
  return "min,max,mean,var,skew,kurt_excess,energy,rms,max_abs,n_zero,"
         "min_nonzero_abs";
}

/// Write the values of one accumulator in the order of statsCsvColumns().
inline void writeStatsRow(std::ostream& os, const Moments& m)
{
  char buf[512];
  std::snprintf(buf, sizeof buf,
                "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%lld,%.9g",
                m.min, m.max, m.mean, m.variance(), m.skewness(),
                m.kurtosis_excess(), m.energy, m.rms(), m.max_abs,
                static_cast<long long>(m.n_zero), m.min_nz());
  os << buf;
}

/// Statistics of one sismogram, accumulated sample by sample (host).
struct SismoAccumulator
{
  Moments m;
  double t_peak = 0.0;  // time of max |p|
  void add(double value, double t)
  {
    const double before = m.max_abs;
    m.add(value);
    if (m.max_abs > before) t_peak = t;
  }
};

/// Same statistics from a host buffer (the field has been copied first).
inline Moments momentsOnHost(const std::vector<float>& buf)
{
  Moments m;
  for (float v : buf) m.add(static_cast<double>(v));
  return m;
}

/**
 * One-sided Jacobi (Hestenes) SVD of a small square matrix K (n x n, row-major).
 * On exit: sigma[j] (sorted, decreasing) and U (n x n, row-major, column j =
 * left singular vector j). Accurate also for tiny singular values, and short:
 * no LAPACK needed (no external dependency allowed in the application).
 */
inline void smallSvd(std::vector<double> K, int n, std::vector<double>& sigma,
                     std::vector<double>& U)
{
  std::vector<double> A = K;  // columns are rotated until they are orthogonal
  for (int sweep = 0; sweep < 60; sweep++)
  {
    double off = 0.0;
    for (int p = 0; p < n - 1; p++)
      for (int q = p + 1; q < n; q++)
      {
        double alpha = 0, beta = 0, gamma = 0;
        for (int i = 0; i < n; i++)
        {
          alpha += A[i * n + p] * A[i * n + p];
          beta += A[i * n + q] * A[i * n + q];
          gamma += A[i * n + p] * A[i * n + q];
        }
        if (gamma == 0.0) continue;
        const double denom = std::sqrt(alpha * beta);
        if (denom == 0.0 || std::fabs(gamma) <= 1e-15 * denom) continue;
        off = std::max(off, std::fabs(gamma) / denom);
        const double zeta = (beta - alpha) / (2.0 * gamma);
        const double t = (zeta >= 0 ? 1.0 : -1.0) /
                         (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
        const double c = 1.0 / std::sqrt(1.0 + t * t), s = c * t;
        for (int i = 0; i < n; i++)
        {
          const double a = A[i * n + p], b = A[i * n + q];
          A[i * n + p] = c * a - s * b;
          A[i * n + q] = s * a + c * b;
        }
      }
    if (off <= 1e-15) break;
  }
  std::vector<double> norm(n);
  for (int j = 0; j < n; j++)
  {
    double s2 = 0;
    for (int i = 0; i < n; i++) s2 += A[i * n + j] * A[i * n + j];
    norm[j] = std::sqrt(s2);
  }
  std::vector<int> order(n);
  for (int j = 0; j < n; j++) order[j] = j;
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return norm[a] > norm[b]; });
  sigma.assign(n, 0.0);
  U.assign(static_cast<size_t>(n) * n, 0.0);
  for (int jj = 0; jj < n; jj++)
  {
    const int j = order[jj];
    sigma[jj] = norm[j];
    for (int i = 0; i < n; i++)
      U[i * n + jj] = norm[j] > 0 ? A[i * n + j] / norm[j] : 0.0;
  }
}


// ---------------------------------------------------------------------------
// 3. Velocity of the wave: streaming least squares, sismo picking, sismo SVD
// ---------------------------------------------------------------------------

/**
 * Streaming ordinary least squares y = a + b x. Only 6 numbers are kept, so
 * the regression is EXACT in flux: it gives the same line as the one fitted
 * offline on all the points.
 */
struct Ols
{
  double n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
  void add(double x, double y)
  {
    n += 1.0;
    sx += x;
    sy += y;
    sxx += x * x;
    syy += y * y;
    sxy += x * y;
  }
  /// slope b, intercept a, standard error of b, R^2 (false if < 3 points)
  bool fit(double& a, double& b, double& seB, double& r2) const
  {
    if (n < 3) return false;
    const double dx = sxx - sx * sx / n, dy = syy - sy * sy / n;
    if (dx <= 0) return false;
    const double cxy = sxy - sx * sy / n;
    b = cxy / dx;
    a = (sy - b * sx) / n;
    const double sse = std::max(0.0, dy - b * cxy);
    seB = std::sqrt(sse / (n - 2.0) / dx);
    r2 = dy > 0 ? 1.0 - sse / dy : 0.0;
    return true;
  }
};

/// Arrival time of the direct wave in one sismogram (same rule as pick_arrival
/// in analysis/adhoc_ml.py): first sample above 2 % of max|s|, then the peak of
/// |s| in the next `window` seconds (the later reflections are ignored).
inline double pickArrival(const std::vector<float>& s, double dt,
                          double coarseRel = 0.02, double window = 0.25)
{
  double amax = 0.0;
  for (float v : s) amax = std::max(amax, std::fabs(static_cast<double>(v)));
  size_t i0 = 0;
  while (i0 < s.size() && std::fabs(static_cast<double>(s[i0])) < coarseRel * amax) i0++;
  if (i0 >= s.size()) i0 = 0;
  const size_t i1 = std::min(s.size(), i0 + static_cast<size_t>(std::llround(window / dt)));
  size_t best = i0;
  double bv = -1.0;
  for (size_t i = i0; i < i1; i++)
  {
    const double a = std::fabs(static_cast<double>(s[i]));
    if (a > bv)
    {
      bv = a;
      best = i;
    }
  }
  return static_cast<double>(best) * dt;
}

/**
 * Streaming SVD of the sismo matrix [receivers x time]: the singular values are
 * the square roots of the eigenvalues of G = sum_t s(t) s(t)^T, a small
 * receivers x receivers matrix that is updated at every time step. EXACT in
 * flux (up to the accuracy of the Gram matrix for the smallest singular values).
 */
class SismoGram
{
 public:
  explicit SismoGram(int nReceivers) : n_(nReceivers), G_(static_cast<size_t>(nReceivers) * nReceivers, 0.0) {}
  /// column s(t): one value per receiver
  void add(const std::vector<double>& s)
  {
    for (int i = 0; i < n_; i++)
      for (int j = 0; j <= i; j++) G_[static_cast<size_t>(i) * n_ + j] += s[i] * s[j];
  }
  /// singular values of the sismo matrix, decreasing
  std::vector<double> singularValues() const
  {
    std::vector<double> full(static_cast<size_t>(n_) * n_);
    for (int i = 0; i < n_; i++)
      for (int j = 0; j <= i; j++) full[i * n_ + j] = full[j * n_ + i] = G_[static_cast<size_t>(i) * n_ + j];
    std::vector<double> ev, U;
    smallSvd(full, n_, ev, U);  // symmetric PSD: singular values = eigenvalues
    for (auto& e : ev) e = std::sqrt(std::max(e, 0.0));
    return ev;
  }
  int size() const { return n_; }

 private:
  int n_;
  std::vector<double> G_;
};

#ifdef USE_KOKKOS

/// Kokkos reduction over the nodes of one column of a 2D field: each thread
/// accumulates its chunk with Welford, partial results are merged with the
/// Chan formulas. Only the (~100 bytes) result goes back to the host.
struct MomentsReducer
{
  using value_type = Moments;
  arrayReal field;
  int col;
  double offset = 0.0;  // added to every value (stress test of the variance)
  KOKKOS_INLINE_FUNCTION void operator()(const int i, Moments& m) const
  {
    m.add(static_cast<double>(field(i, col)) + offset);
  }
  KOKKOS_INLINE_FUNCTION void init(Moments& m) const { m = Moments(); }
  KOKKOS_INLINE_FUNCTION void join(Moments& dst, const Moments& src) const
  {
    dst.merge(src);
  }
};

/// Statistics of column `col` of `field`, computed where the data lives.
inline Moments momentsOnDevice(const arrayReal& field, int col, int nNodes,
                               double offset = 0.0)
{
  Moments result;
  Kokkos::parallel_reduce("insitu_moments",
                          Kokkos::RangePolicy<>(0, nNodes),
                          MomentsReducer{field, col, offset}, result);
  Kokkos::fence();
  return result;
}

// ---------------------------------------------------------------------------
// 1b. Three ways to compute a variance (comparison asked by the TP)
//
//   naive         E[x^2] - E[x]^2      parallel (two sums), UNSTABLE
//   welford       classic Welford      sequential only (each step needs the
//                                      previous mean): host loop
//   welford+chan  Welford per thread   parallel_reduce, partial results merged
//                 + Chan merge         (Chan formula), stable
//
// All use population variance (divide by n). The reference is a two-pass
// computation in long double (mean first, then the sum of squared deviations).
// ---------------------------------------------------------------------------

#endif  // USE_KOKKOS (host-only helpers below, also needed by the vector build)

/// Sums needed by the naive formula.
struct Sums
{
  double n = 0, s1 = 0, s2 = 0;
};

/// Naive variance from the sums: E[x^2] - E[x]^2. When |mean| >> std the two
/// terms are nearly equal and their difference keeps few (or no) digits.
inline double varianceFromSums(const Sums& s)
{
  if (s.n <= 0) return 0.0;
  const double m = s.s1 / s.n;
  return s.s2 / s.n - m * m;
}

/// Classic (sequential) Welford variance over a host buffer.
inline double varianceWelfordSequential(const std::vector<float>& v,
                                        double offset = 0.0)
{
  double n = 0, mean = 0, M2 = 0;
  for (float f : v)
  {
    const double x = static_cast<double>(f) + offset;
    n += 1.0;
    const double d = x - mean;
    mean += d / n;
    M2 += d * (x - mean);
  }
  return n > 0 ? M2 / n : 0.0;
}

/// Two-pass reference in long double (not streaming: needs the whole buffer).
inline double varianceReference(const std::vector<float>& v, double offset = 0.0)
{
  if (v.empty()) return 0.0;
  long double s = 0.0L;
  for (float f : v) s += static_cast<long double>(f) + offset;
  const long double mean = s / v.size();
  long double m2 = 0.0L;
  for (float f : v)
  {
    const long double d = static_cast<long double>(f) + offset - mean;
    m2 += d * d;
  }
  return static_cast<double>(m2 / v.size());
}

#ifdef USE_KOKKOS
/// Naive variance: parallel_reduce of (n, sum x, sum x^2).
struct SumsReducer
{
  using value_type = Sums;
  arrayReal field;
  int col;
  double offset = 0.0;
  KOKKOS_INLINE_FUNCTION void operator()(const int i, Sums& s) const
  {
    const double x = static_cast<double>(field(i, col)) + offset;
    s.n += 1.0;
    s.s1 += x;
    s.s2 += x * x;
  }
  KOKKOS_INLINE_FUNCTION void init(Sums& s) const { s = Sums(); }
  KOKKOS_INLINE_FUNCTION void join(Sums& d, const Sums& o) const
  {
    d.n += o.n;
    d.s1 += o.s1;
    d.s2 += o.s2;
  }
};

/// Variance-only Welford + Chan (n, mean, M2): the fair counterpart of the
/// naive reduction, without the extra moments/min/max carried by Moments.
struct MeanM2
{
  double n = 0, mean = 0, M2 = 0;
};

struct WelfordChanVarReducer
{
  using value_type = MeanM2;
  arrayReal field;
  int col;
  double offset = 0.0;
  KOKKOS_INLINE_FUNCTION void operator()(const int i, MeanM2& w) const
  {
    const double x = static_cast<double>(field(i, col)) + offset;
    w.n += 1.0;
    const double d = x - w.mean;
    w.mean += d / w.n;
    w.M2 += d * (x - w.mean);
  }
  KOKKOS_INLINE_FUNCTION void init(MeanM2& w) const { w = MeanM2(); }
  KOKKOS_INLINE_FUNCTION void join(MeanM2& a, const MeanM2& b) const
  {
    if (b.n == 0.0) return;
    if (a.n == 0.0)
    {
      a = b;
      return;
    }
    const double n = a.n + b.n, d = b.mean - a.mean;
    a.M2 += b.M2 + d * d * a.n * b.n / n;  // Chan et al.
    a.mean += d * b.n / n;
    a.n = n;
  }
};

inline double varianceWelfordChanOnDevice(const arrayReal& field, int col,
                                          int nNodes, double offset = 0.0)
{
  MeanM2 w;
  Kokkos::parallel_reduce("insitu_welford_chan_var",
                          Kokkos::RangePolicy<>(0, nNodes),
                          WelfordChanVarReducer{field, col, offset}, w);
  Kokkos::fence();
  return w.n > 0 ? w.M2 / w.n : 0.0;
}

inline double varianceNaiveOnDevice(const arrayReal& field, int col, int nNodes,
                                    double offset = 0.0)
{
  Sums s;
  Kokkos::parallel_reduce("insitu_naive_var", Kokkos::RangePolicy<>(0, nNodes),
                          SumsReducer{field, col, offset}, s);
  Kokkos::fence();
  return varianceFromSums(s);
}

// ---------------------------------------------------------------------------
// 2. Streaming POD (incremental SVD)
// ---------------------------------------------------------------------------

/**
 * Streaming POD by incremental SVD.
 *
 * It maintains an orthonormal basis Q (N x rank) of the span of the snapshots
 * seen so far and the corresponding singular values sigma, so that
 *   [x_1 ... x_k]  ~=  Q * diag(sigma) * V^T        (V is never stored)
 * When a new snapshot x arrives:
 *   m = Q^T x,  p = x - Q m,  rho = |p|            (projection / residual)
 *   K = [[diag(sigma), m], [0, rho]]  = U_K S V_K^T (small SVD, host)
 *   Q <- [Q, p/rho] U_K,  keep the `maxRank` largest singular values.
 * Everything of size N (reductions, residual, basis rotation) runs on the
 * device; only the small (rank+1)-vector m and the small matrix K cross the
 * bus.
 *
 * Uncentered (POD, like analysis/adhoc_ml.py). The exact singular values of
 * the snapshot matrix are those of its Gram matrix; the streaming result
 * differs only by the energy of the truncated modes (tracked in
 * truncatedEnergy()).
 */
class StreamingPOD
{
 public:
  static constexpr int kMaxRank = 63;  // local array bound in the rotate kernel

  StreamingPOD(int nNodes, int maxRank)
      : N_(nNodes), maxRank_(std::min(maxRank, kMaxRank))
  {
    if (maxRank_ < 1) throw std::runtime_error("insitu pod rank must be >= 1");
    Q_ = allocateArray2D<arrayReal>(N_, maxRank_ + 1, "insituPodBasis");
    m_ = Kokkos::View<double*, MemSpace>("insituPodCoeff", maxRank_ + 2);
    U_ = Kokkos::View<double*, MemSpace>("insituPodRot",
                                         (maxRank_ + 1) * (maxRank_ + 1));
  }

  /// Feed the snapshot stored in column `col` of `field`.
  void update(const arrayReal& field, int col)
  {
    const int N = N_, r = rank_;
    auto Q = Q_;
    const double xx = dotXX(field, col);
    if (xx <= 0.0) return;  // zero field (e.g. t = 0): nothing to learn
    totalEnergy_ += xx;
    nFed_++;

    // m = Q^T x ; p = x - Q m ; second pass of Gram-Schmidt ("twice is
    // enough") so the basis stays orthonormal over many updates.
    std::vector<double> m(r, 0.0);
    for (int j = 0; j < r; j++) m[j] = dotQ(field, col, j);
    setCoeff(m, r);
    auto mv = m_;
    Kokkos::parallel_for(
        "insitu_residual", Kokkos::RangePolicy<>(0, N),
        KOKKOS_LAMBDA(const int i) {
          double s = field(i, col);
          for (int j = 0; j < r; j++) s -= mv(j) * Q(i, j);
          Q(i, r) = static_cast<float>(s);
        });
    Kokkos::fence();
    std::vector<double> m2(r, 0.0);
    for (int j = 0; j < r; j++) m2[j] = dotQcol(j, r);
    for (int j = 0; j < r; j++) m[j] += m2[j];
    setCoeff(m2, r);
    Kokkos::parallel_for(
        "insitu_residual2", Kokkos::RangePolicy<>(0, N),
        KOKKOS_LAMBDA(const int i) {
          double s = Q(i, r);
          for (int j = 0; j < r; j++) s -= mv(j) * Q(i, j);
          Q(i, r) = static_cast<float>(s);
        });
    Kokkos::fence();
    const double rho = std::sqrt(dotQcol(r, r));
    const bool grows = rho > 1e-6 * std::sqrt(xx);  // new direction?
    if (grows)
    {
      const double inv = 1.0 / rho;
      Kokkos::parallel_for(
          "insitu_normalise", Kokkos::RangePolicy<>(0, N),
          KOKKOS_LAMBDA(const int i) {
            Q(i, r) = static_cast<float>(Q(i, r) * inv);
          });
    }
    else
    {
      Kokkos::parallel_for(
          "insitu_zero", Kokkos::RangePolicy<>(0, N),
          KOKKOS_LAMBDA(const int i) { Q(i, r) = 0.0f; });
    }
    Kokkos::fence();

    // small SVD of K = [[diag(sigma), m], [0, rho]]
    const int n = r + 1;
    std::vector<double> K(static_cast<size_t>(n) * n, 0.0);
    for (int j = 0; j < r; j++)
    {
      K[j * n + j] = sigma_[j];
      K[j * n + r] = m[j];
    }
    K[r * n + r] = grows ? rho : 0.0;
    std::vector<double> s, Uk;
    smallSvd(K, n, s, Uk);

    int keep = 0;
    while (keep < n && keep < maxRank_ && s[keep] > 1e-12 * s[0]) keep++;
    for (int j = keep; j < n; j++) truncatedEnergy_ += s[j] * s[j];

    // Q <- [Q, p/rho] * Uk(:, 0:keep), in place, row by row
    auto Uv = U_;
    for (int a = 0; a < n; a++)
      for (int b = 0; b < keep; b++) Uv(a * keep + b) = Uk[a * n + b];
    Kokkos::parallel_for(
        "insitu_rotate", Kokkos::RangePolicy<>(0, N),
        KOKKOS_LAMBDA(const int i) {
          float row[kMaxRank + 1];
          for (int a = 0; a < n; a++) row[a] = Q(i, a);
          for (int b = 0; b < keep; b++)
          {
            double acc = 0.0;
            for (int a = 0; a < n; a++) acc += row[a] * Uv(a * keep + b);
            Q(i, b) = static_cast<float>(acc);
          }
        });
    Kokkos::fence();
    rank_ = keep;
    sigma_.assign(s.begin(), s.begin() + keep);
  }

  int rank() const { return rank_; }
  int snapshotsFed() const { return nFed_; }
  const std::vector<double>& sigma() const { return sigma_; }
  double totalEnergy() const { return totalEnergy_; }
  double truncatedEnergy() const { return truncatedEnergy_; }
  size_t memoryBytes() const
  {
    return static_cast<size_t>(N_) * (maxRank_ + 1) * sizeof(float);
  }

  /// insitu_pod.json: singular values, energy fractions, bookkeeping.
  void writeJson(const std::string& path, int snapInterval, double dt,
                 const std::string& modesFile) const
  {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot write " + path);
    f.precision(12);
    f << "{\n  \"n_nodes\": " << N_ << ",\n  \"max_rank\": " << maxRank_
      << ",\n  \"rank\": " << rank_ << ",\n  \"snapshots_fed\": " << nFed_
      << ",\n  \"interval_iterations\": " << snapInterval
      << ",\n  \"dt\": " << dt
      << ",\n  \"total_energy\": " << totalEnergy_
      << ",\n  \"truncated_energy\": " << truncatedEnergy_
      << ",\n  \"basis_bytes\": " << memoryBytes() << ",\n  \"sigma\": [";
    for (int j = 0; j < rank_; j++) f << (j ? ", " : "") << sigma_[j];
    f << "],\n  \"energy_fraction\": [";
    for (int j = 0; j < rank_; j++)
      f << (j ? ", " : "") << sigma_[j] * sigma_[j] / totalEnergy_;
    f << "],\n  \"modes_file\": \"" << modesFile << "\"\n}\n";
  }

  /// Modes as raw float32, mode-major: file shape [rank, n_nodes].
  void writeModes(const std::string& path) const
  {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write " + path);
    std::vector<float> col(N_);
    for (int j = 0; j < rank_; j++)
    {
      for (int i = 0; i < N_; i++) col[i] = Q_(i, j);
      f.write(reinterpret_cast<const char*>(col.data()),
              col.size() * sizeof(float));
    }
  }


 // Public on purpose: CUDA extended lambdas (KOKKOS_LAMBDA) cannot live in
 // private/protected member functions. Internal helpers, not an API.
  void setCoeff(const std::vector<double>& m, int r)
  {
    for (int j = 0; j < r; j++) m_(j) = m[j];
  }

  double dotXX(const arrayReal& field, int col) const
  {
    double s = 0.0;
    Kokkos::parallel_reduce(
        "insitu_xx", Kokkos::RangePolicy<>(0, N_),
        KOKKOS_LAMBDA(const int i, double& a) {
          const double v = field(i, col);
          a += v * v;
        },
        s);
    return s;
  }
  double dotQ(const arrayReal& field, int col, int j) const
  {
    double s = 0.0;
    auto Q = Q_;
    Kokkos::parallel_reduce(
        "insitu_qtx", Kokkos::RangePolicy<>(0, N_),
        KOKKOS_LAMBDA(const int i, double& a) {
          a += static_cast<double>(Q(i, j)) * field(i, col);
        },
        s);
    return s;
  }
  double dotQcol(int j, int k) const
  {
    double s = 0.0;
    auto Q = Q_;
    Kokkos::parallel_reduce(
        "insitu_qtp", Kokkos::RangePolicy<>(0, N_),
        KOKKOS_LAMBDA(const int i, double& a) {
          a += static_cast<double>(Q(i, j)) * Q(i, k);
        },
        s);
    return s;
  }

 private:
  int N_, maxRank_, rank_ = 0, nFed_ = 0;
  double totalEnergy_ = 0.0, truncatedEnergy_ = 0.0;
  std::vector<double> sigma_;
  arrayReal Q_;
  Kokkos::View<double*, MemSpace> m_, U_;

};


// ---------------------------------------------------------------------------
// 4. Position of the wave peak (velocity), per-node maps, k-means on the maps
// ---------------------------------------------------------------------------

#endif  // USE_KOKKOS

/// Node holding the largest |p| of the field, and that value.
struct ArgMaxAbs
{
  double v = -1.0;
  int i = -1;
};

#ifdef USE_KOKKOS

struct ArgMaxReducer
{
  using value_type = ArgMaxAbs;
  arrayReal field;
  int col;
  KOKKOS_INLINE_FUNCTION void operator()(const int n, ArgMaxAbs& m) const
  {
    double a = static_cast<double>(field(n, col));
    if (a < 0) a = -a;
    if (a > m.v)
    {
      m.v = a;
      m.i = n;
    }
  }
  KOKKOS_INLINE_FUNCTION void init(ArgMaxAbs& m) const { m = ArgMaxAbs(); }
  KOKKOS_INLINE_FUNCTION void join(ArgMaxAbs& d, const ArgMaxAbs& o) const
  {
    if (o.v > d.v || (o.v == d.v && o.i >= 0 && (d.i < 0 || o.i < d.i))) d = o;
  }
};

/// max |p| and where it is (ties: smallest node index). The crest of the
/// wavelet is the maximum of |p|, so its distance to the source grows at the
/// wave speed: only the result (12 bytes) leaves the device.
inline ArgMaxAbs argMaxAbsOnDevice(const arrayReal& field, int col, int nNodes)
{
  ArgMaxAbs r;
  Kokkos::parallel_reduce("insitu_argmax", Kokkos::RangePolicy<>(0, nNodes),
                          ArgMaxReducer{field, col}, r);
  Kokkos::fence();
  return r;
}

/**
 * Maps accumulated over ALL the analysed time steps, one value per node, in a
 * single 3D array at the end of the run (what an ad-hoc workflow could only get
 * from snapshots saved at every step):
 *   maxAbs   max over time of |p|                        (peak amplitude map)
 *   tFirst   first iteration with |p| >= rel * running global max |p|
 *            (first-arrival map: it draws the wave front)
 *   tPeak    iteration at which |p| is maximal           (peak-arrival map)
 * Memory: 3 values per node, whatever the number of time steps.
 */
class NodeMaps
{
 public:
  NodeMaps(int nNodes, double arrivalRel)
      : N_(nNodes), rel_(arrivalRel)
  {
    maxAbs = allocateVector<vectorReal>(N_, "insituMapMaxAbs");
    tFirst = allocateVector<vectorInt>(N_, "insituMapFirst");
    tPeak = allocateVector<vectorInt>(N_, "insituMapPeak");
    Kokkos::deep_copy(maxAbs, 0.0f);
    Kokkos::deep_copy(tFirst, -1);
    Kokkos::deep_copy(tPeak, -1);
  }

  /// Update the maps with the field of iteration `it`; `globalMax` = max |p| of
  /// all the fields seen so far (including this one).
  void update(const arrayReal& field, int col, int it, double globalMax)
  {
    MapsUpdate f{field, col, maxAbs, tFirst, tPeak, it, rel_ * globalMax};
    Kokkos::parallel_for("insitu_maps", Kokkos::RangePolicy<>(0, N_), f);
    Kokkos::fence();
    lastIt = it;
    runningMax = globalMax;
  }

  struct MapsUpdate
  {
    arrayReal field;
    int col;
    vectorReal maxAbs;
    vectorInt tFirst, tPeak;
    int it;
    double thr;
    KOKKOS_INLINE_FUNCTION void operator()(const int n) const
    {
      double a = static_cast<double>(field(n, col));
      if (a < 0) a = -a;
      if (a > 0.0)
      {
        if (tFirst(n) < 0 && a >= thr) tFirst(n) = it;
        if (a > static_cast<double>(maxAbs(n)))
        {
          maxAbs(n) = static_cast<float>(a);
          tPeak(n) = it;
        }
      }
    }
  };

  int nodes() const { return N_; }
  size_t memoryBytes() const { return static_cast<size_t>(N_) * 3 * sizeof(float); }

  vectorReal maxAbs;
  vectorInt tFirst, tPeak;
  int lastIt = 0;
  double runningMax = 0.0;

 private:
  int N_;
  double rel_;
};

/// Write a map as raw binary (float32 or int32, one value per node).
template <class V>
inline void writeMap(const std::string& path, const V& v, int n)
{
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot write " + path);
  using T = typename V::non_const_value_type;
  std::vector<T> buf(n);
  for (int i = 0; i < n; i++) buf[i] = v(i);
  f.write(reinterpret_cast<const char*>(buf.data()), buf.size() * sizeof(T));
}

/**
 * k-means (Lloyd) of the nodes on three features computed from the NodeMaps:
 *   f0 = tFirst * dt / tEnd,  f1 = tPeak * dt / tEnd   (never reached: 1)
 *   f2 = (clip(log10 maxAbs, M-10, M) - (M-10)) / 10,  M = log10 of the global max
 * Why not the envelope used by the ad-hoc k-means (analysis/adhoc_ml.py,
 * node_features)? That one needs |p|(t) of every node at every snapshot, i.e.
 * the whole [nodes x time] matrix. Here a node is described by 3 numbers that
 * are accumulated in flux. The assignment/update steps run on the device
 * (parallel_reduce of per-cluster sums), k-means++ initialisation on a small
 * sample on the host.
 */
class KMeansMaps
{
 public:
  static constexpr int kMaxK = 8;
  struct Sums
  {
    double n[kMaxK];
    double s[kMaxK][3];
    double inertia;
  };
  struct Reducer
  {
    using value_type = Sums;
    vectorReal maxAbs;
    vectorInt tFirst, tPeak;
    Kokkos::View<double*, MemSpace> c;  // k x 3 centroids, row-major
    int k;
    double dt, tEnd, lo;
    KOKKOS_INLINE_FUNCTION void feat(int n, double* f) const
    {
      const int a = tFirst(n), b = tPeak(n);
      f[0] = a < 0 ? 1.0 : a * dt / tEnd;
      f[1] = b < 0 ? 1.0 : b * dt / tEnd;
      double m = static_cast<double>(maxAbs(n));
      double v = m > 1e-300 ? Kokkos::log10(m) : lo;
      if (v < lo) v = lo;
      if (v > lo + 10.0) v = lo + 10.0;
      f[2] = (v - lo) / 10.0;
    }
    KOKKOS_INLINE_FUNCTION void operator()(const int n, Sums& r) const
    {
      double f[3];
      feat(n, f);
      int best = 0;
      double bd = 1e300;
      for (int j = 0; j < k; j++)
      {
        double d = 0.0;
        for (int q = 0; q < 3; q++)
        {
          const double e = f[q] - c(j * 3 + q);
          d += e * e;
        }
        if (d < bd)
        {
          bd = d;
          best = j;
        }
      }
      r.n[best] += 1.0;
      for (int q = 0; q < 3; q++) r.s[best][q] += f[q];
      r.inertia += bd;
    }
    KOKKOS_INLINE_FUNCTION void init(Sums& r) const
    {
      for (int j = 0; j < kMaxK; j++)
      {
        r.n[j] = 0.0;
        for (int q = 0; q < 3; q++) r.s[j][q] = 0.0;
      }
      r.inertia = 0.0;
    }
    KOKKOS_INLINE_FUNCTION void join(Sums& d, const Sums& o) const
    {
      for (int j = 0; j < kMaxK; j++)
      {
        d.n[j] += o.n[j];
        for (int q = 0; q < 3; q++) d.s[j][q] += o.s[j][q];
      }
      d.inertia += o.inertia;
    }
  };

  struct Labeler
  {
    Reducer r;
    vectorInt labels;
    KOKKOS_INLINE_FUNCTION void operator()(const int n) const
    {
      double f[3];
      r.feat(n, f);
      int best = 0;
      double bd = 1e300;
      for (int j = 0; j < r.k; j++)
      {
        double d = 0.0;
        for (int q = 0; q < 3; q++)
        {
          const double e = f[q] - r.c(j * 3 + q);
          d += e * e;
        }
        if (d < bd)
        {
          bd = d;
          best = j;
        }
      }
      labels(n) = best;
    }
  };

  /// Run the clustering (call once, at the end of the run).
  void fit(const NodeMaps& maps, int k, double dt, int seed = 0)
  {
    if (k < 2 || k > kMaxK) throw std::runtime_error("insitu kmeans: k must be in [2, 8]");
    const int N = maps.nodes();
    const double tEnd = std::max(1, maps.lastIt) * dt;
    const double M = maps.runningMax > 0 ? std::log10(maps.runningMax) : 0.0;
    Reducer red{maps.maxAbs, maps.tFirst, maps.tPeak,
                Kokkos::View<double*, MemSpace>("insituKmCentroids", k * 3), k, dt, tEnd, M - 10.0};
    k_ = k;

    // k-means++ seeding on a small sample (host); each seeding is then refined by
    // Lloyd on ALL the nodes on the device (one pass over the maps per iteration,
    // cheap on the GPU) and the run with the smallest inertia is kept. Several
    // starts matter: Lloyd only finds a local minimum.
    const int S = std::min(N, 20000);
    std::vector<std::array<double, 3>> sample(S);
    for (int i = 0; i < S; i++)
    {
      const int n = static_cast<int>(static_cast<long long>(i) * N / S);
      double f[3];
      red.feat(n, f);
      sample[i] = {f[0], f[1], f[2]};
    }
    auto d2 = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
      double d = 0;
      for (int q = 0; q < 3; q++) d += (a[q] - b[q]) * (a[q] - b[q]);
      return d;
    };
    unsigned long long rng = 88172645463325252ULL + seed;
    auto rnd = [&]() {  // xorshift64: reproducible, no dependency
      rng ^= rng << 13;
      rng ^= rng >> 7;
      rng ^= rng << 17;
      return (rng >> 11) * (1.0 / 9007199254740992.0);
    };
    const int nInit = 5;
    std::vector<double> c, bestCentroids;
    double bestInertia = 1e300;
    int bestIterations = 0;
    for (int init = 0; init < nInit; init++)
    {
      std::vector<std::array<double, 3>> C{sample[static_cast<int>(rnd() * S) % S]};
      std::vector<double> dm(S, 1e300);
      while (static_cast<int>(C.size()) < k)
      {
        double tot = 0;
        for (int i = 0; i < S; i++)
        {
          dm[i] = std::min(dm[i], d2(sample[i], C.back()));
          tot += dm[i];
        }
        const double r = rnd() * tot;
        double acc = 0;
        int pick = S - 1;
        for (int i = 0; i < S; i++)
        {
          acc += dm[i];
          if (acc >= r)
          {
            pick = i;
            break;
          }
        }
        C.push_back(sample[pick]);
      }
      c.assign(k * 3, 0.0);
      for (int j = 0; j < k; j++) for (int q = 0; q < 3; q++) c[j * 3 + q] = C[j][q];

      double inertia = 0.0;
      int iters = 0;
      for (int it = 0; it < 100; it++)
      {
        for (int i = 0; i < k * 3; i++) red.c(i) = c[i];
        Sums r;
        Kokkos::parallel_reduce("insitu_kmeans", Kokkos::RangePolicy<>(0, N), red, r);
        Kokkos::fence();
        double shift = 0;
        for (int j = 0; j < k; j++)
          if (r.n[j] > 0)
            for (int q = 0; q < 3; q++)
            {
              const double nc = r.s[j][q] / r.n[j];
              shift = std::max(shift, std::fabs(nc - c[j * 3 + q]));
              c[j * 3 + q] = nc;
            }
        inertia = r.inertia;  // of the centroids BEFORE this update
        iters = it + 1;
        if (shift < 1e-7) break;
      }
      if (inertia < bestInertia)
      {
        bestInertia = inertia;
        bestCentroids = c;
        bestIterations = iters;
      }
    }
    c = bestCentroids;
    iterations_ = bestIterations;
    inertia_ = bestInertia;

    // number the clusters by increasing first-arrival time of the centroid
    std::vector<int> order(k);
    for (int j = 0; j < k; j++) order[j] = j;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return c[a * 3] < c[b * 3]; });
    centroids_.assign(k * 3, 0.0);
    for (int j = 0; j < k; j++)
      for (int q = 0; q < 3; q++) centroids_[j * 3 + q] = c[order[j] * 3 + q];
    for (int i = 0; i < k * 3; i++) red.c(i) = centroids_[i];
    labels_ = allocateVector<vectorInt>(N, "insituKmLabels");
    Kokkos::parallel_for("insitu_kmeans_labels", Kokkos::RangePolicy<>(0, N), Labeler{red, labels_});
    Kokkos::fence();
    sizes_.assign(k, 0);
    for (int i = 0; i < N; i++) sizes_[labels_(i)]++;
    {  // inertia of the final (sorted) centroids
      Sums r;
      Kokkos::parallel_reduce("insitu_kmeans_final", Kokkos::RangePolicy<>(0, N), red, r);
      Kokkos::fence();
      inertia_ = r.inertia;
    }
    n_ = N;
    dt_ = dt;
    tEnd_ = tEnd;
  }

  void write(const std::string& folder) const
  {
    {
      std::ofstream f(folder + "/insitu_kmeans_labels.bin", std::ios::binary);
      if (!f) throw std::runtime_error("Cannot write insitu_kmeans_labels.bin");
      std::vector<signed char> buf(n_);
      for (int i = 0; i < n_; i++) buf[i] = static_cast<signed char>(labels_(i));
      f.write(reinterpret_cast<const char*>(buf.data()), buf.size());
    }
    std::ofstream f(folder + "/insitu_kmeans.json");
    if (!f) throw std::runtime_error("Cannot write insitu_kmeans.json");
    f.precision(12);
    f << "{\n  \"k\": " << k_ << ",\n  \"n_nodes\": " << n_ << ",\n  \"iterations\": " << iterations_
      << ",\n  \"inertia\": " << inertia_ << ",\n  \"t_end\": " << tEnd_
      << ",\n  \"features\": [\"t_first/t_end\", \"t_peak/t_end\", \"log10_max_abs_scaled\"]"
      << ",\n  \"sizes\": [";
    for (int j = 0; j < k_; j++) f << (j ? ", " : "") << sizes_[j];
    f << "],\n  \"centroids\": [";
    for (int j = 0; j < k_; j++)
      f << (j ? ", " : "") << "[" << centroids_[j * 3] << ", " << centroids_[j * 3 + 1] << ", " << centroids_[j * 3 + 2] << "]";
    f << "]\n}\n";
  }

 private:
  int k_ = 0, n_ = 0, iterations_ = 0;
  double inertia_ = 0.0, dt_ = 0.0, tEnd_ = 0.0;
  std::vector<double> centroids_;
  std::vector<long long> sizes_;
  vectorInt labels_;
};

#endif  // USE_KOKKOS

}  // namespace insitu
