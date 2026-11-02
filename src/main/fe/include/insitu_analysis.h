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
#endif  // USE_KOKKOS

// ---------------------------------------------------------------------------
// 2. Streaming POD (incremental SVD)
// ---------------------------------------------------------------------------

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

#endif  // USE_KOKKOS

}  // namespace insitu
