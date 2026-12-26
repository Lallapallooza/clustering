#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "clustering/always_assert.h"
#include "clustering/math/defaults.h"
#include "clustering/math/detail/pairwise_threshold_outer.h"
#include "clustering/math/detail/pairwise_threshold_outer_i16.h"
#include "clustering/math/gemm.h"
#include "clustering/math/thread.h"
#include "clustering/ndarray.h"

#ifdef CLUSTERING_USE_AVX2
#include <immintrin.h>
#endif

// The dispatch metric n*m*d must not wrap. Realistic clustering sizes stay well inside 2^63 on
// any LP64 / LLP64 platform we target; a 32-bit size_t would overflow the metric long before it
// overflows an allocation. Pin the platform expectation so a stray cross-compile flags instead of
// silently under-counting.
static_assert(sizeof(std::size_t) >= 8, "pairwise dispatch assumes a 64-bit std::size_t");

namespace clustering::math {

namespace detail {

/**
 * @brief Tag identifying which inner kernel executed for a pairwise distance request.
 *
 * Test surface only. The public @ref pairwiseSqEuclidean dispatches between the SIMD-per-pair
 * path and the GEMM-identity path and exposes no indication of which ran; this enum lets the
 * dispatch tests pin the branch crisply without inspecting wall-clock or numerics.
 */
enum class PairwisePath : std::uint8_t { Simd, Gemm };

#ifdef CLUSTERING_USE_AVX2

inline float horizontalSumAvx2(__m256 v) noexcept {
  // Fold the 256-bit accumulator to a scalar with shuffles plus adds rather than `vhaddps`, which
  // is two micro-ops on Zen and saturates the shuffle port. The lane reduction is the same eight
  // sums in a different association; the final bit can differ but the clustering is invariant to
  // that last-bit jitter.
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

inline double horizontalSumAvx2(__m256d v) noexcept {
  const __m128d lo = _mm256_castpd256_pd128(v);
  const __m128d hi = _mm256_extractf128_pd(v, 1);
  const __m128d s = _mm_add_pd(lo, hi);
  return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

inline float sqEuclideanRowAvx2(const float *xRow, const float *yRow, std::size_t d) noexcept {
  // Four independent FMA chains keep both FMA pipes busy across 4-cycle FMA latency on Zen/Skylake
  // while avoiding per-load alignment branches (unaligned AVX2 loads match aligned throughput on
  // aligned addresses).
  __m256 a0 = _mm256_setzero_ps();
  __m256 a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps();
  __m256 a3 = _mm256_setzero_ps();
  std::size_t k = 0;
  for (; k + 32 <= d; k += 32) {
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xRow + k), _mm256_loadu_ps(yRow + k));
    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xRow + k + 8), _mm256_loadu_ps(yRow + k + 8));
    const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(xRow + k + 16), _mm256_loadu_ps(yRow + k + 16));
    const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(xRow + k + 24), _mm256_loadu_ps(yRow + k + 24));
    a0 = _mm256_fmadd_ps(d0, d0, a0);
    a1 = _mm256_fmadd_ps(d1, d1, a1);
    a2 = _mm256_fmadd_ps(d2, d2, a2);
    a3 = _mm256_fmadd_ps(d3, d3, a3);
  }
  __m256 ae = _mm256_add_ps(a0, a2);
  __m256 ao = _mm256_add_ps(a1, a3);
  if (k + 16 <= d) {
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xRow + k), _mm256_loadu_ps(yRow + k));
    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xRow + k + 8), _mm256_loadu_ps(yRow + k + 8));
    ae = _mm256_fmadd_ps(d0, d0, ae);
    ao = _mm256_fmadd_ps(d1, d1, ao);
    k += 16;
  }
  if (k + 8 <= d) {
    const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(xRow + k), _mm256_loadu_ps(yRow + k));
    ae = _mm256_fmadd_ps(diff, diff, ae);
    k += 8;
  }
  float tail = 0.0F;
  for (; k < d; ++k) {
    const float diff = xRow[k] - yRow[k];
    tail += diff * diff;
  }
  return horizontalSumAvx2(_mm256_add_ps(ae, ao)) + tail;
}

inline double sqEuclideanRowAvx2(const double *xRow, const double *yRow, std::size_t d) noexcept {
  // See float overload: four FMA chains hide FMA latency at high d without inner-loop branches.
  __m256d a0 = _mm256_setzero_pd();
  __m256d a1 = _mm256_setzero_pd();
  __m256d a2 = _mm256_setzero_pd();
  __m256d a3 = _mm256_setzero_pd();
  std::size_t k = 0;
  for (; k + 16 <= d; k += 16) {
    const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(xRow + k), _mm256_loadu_pd(yRow + k));
    const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(xRow + k + 4), _mm256_loadu_pd(yRow + k + 4));
    const __m256d d2 = _mm256_sub_pd(_mm256_loadu_pd(xRow + k + 8), _mm256_loadu_pd(yRow + k + 8));
    const __m256d d3 =
        _mm256_sub_pd(_mm256_loadu_pd(xRow + k + 12), _mm256_loadu_pd(yRow + k + 12));
    a0 = _mm256_fmadd_pd(d0, d0, a0);
    a1 = _mm256_fmadd_pd(d1, d1, a1);
    a2 = _mm256_fmadd_pd(d2, d2, a2);
    a3 = _mm256_fmadd_pd(d3, d3, a3);
  }
  __m256d ae = _mm256_add_pd(a0, a2);
  __m256d ao = _mm256_add_pd(a1, a3);
  if (k + 8 <= d) {
    const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(xRow + k), _mm256_loadu_pd(yRow + k));
    const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(xRow + k + 4), _mm256_loadu_pd(yRow + k + 4));
    ae = _mm256_fmadd_pd(d0, d0, ae);
    ao = _mm256_fmadd_pd(d1, d1, ao);
    k += 8;
  }
  if (k + 4 <= d) {
    const __m256d diff = _mm256_sub_pd(_mm256_loadu_pd(xRow + k), _mm256_loadu_pd(yRow + k));
    ae = _mm256_fmadd_pd(diff, diff, ae);
    k += 4;
  }
  double tail = 0.0;
  for (; k < d; ++k) {
    const double diff = xRow[k] - yRow[k];
    tail += diff * diff;
  }
  return horizontalSumAvx2(_mm256_add_pd(ae, ao)) + tail;
}

#endif // CLUSTERING_USE_AVX2

template <class T> constexpr std::size_t kAvx2Lanes = std::is_same_v<T, float> ? 8 : 4;

template <class T, Layout LX, Layout LY>
inline T sqEuclideanRow(const NDArray<T, 2, LX> &X, std::size_t i, const NDArray<T, 2, LY> &Y,
                        std::size_t j) noexcept {
  const std::size_t d = X.dim(1);
#ifdef CLUSTERING_USE_AVX2
  if constexpr (LX == Layout::Contig && LY == Layout::Contig) {
    if (d >= kAvx2Lanes<T>) {
      const T *xRow = X.data() + (i * d);
      const T *yRow = Y.data() + (j * d);
      return sqEuclideanRowAvx2(xRow, yRow, d);
    }
  }
#endif
  T sum = T{0};
  for (std::size_t k = 0; k < d; ++k) {
    const T diff = X(i, k) - Y(j, k);
    sum += diff * diff;
  }
  return sum;
}

#ifdef CLUSTERING_USE_AVX2

inline float sqNormRowAvx2(const float *xRow, std::size_t d) noexcept {
  __m256 a0 = _mm256_setzero_ps();
  __m256 a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps();
  __m256 a3 = _mm256_setzero_ps();
  std::size_t k = 0;
  for (; k + 32 <= d; k += 32) {
    const __m256 v0 = _mm256_loadu_ps(xRow + k);
    const __m256 v1 = _mm256_loadu_ps(xRow + k + 8);
    const __m256 v2 = _mm256_loadu_ps(xRow + k + 16);
    const __m256 v3 = _mm256_loadu_ps(xRow + k + 24);
    a0 = _mm256_fmadd_ps(v0, v0, a0);
    a1 = _mm256_fmadd_ps(v1, v1, a1);
    a2 = _mm256_fmadd_ps(v2, v2, a2);
    a3 = _mm256_fmadd_ps(v3, v3, a3);
  }
  __m256 ae = _mm256_add_ps(a0, a2);
  __m256 ao = _mm256_add_ps(a1, a3);
  if (k + 16 <= d) {
    const __m256 v0 = _mm256_loadu_ps(xRow + k);
    const __m256 v1 = _mm256_loadu_ps(xRow + k + 8);
    ae = _mm256_fmadd_ps(v0, v0, ae);
    ao = _mm256_fmadd_ps(v1, v1, ao);
    k += 16;
  }
  if (k + 8 <= d) {
    const __m256 v = _mm256_loadu_ps(xRow + k);
    ae = _mm256_fmadd_ps(v, v, ae);
    k += 8;
  }
  float tail = 0.0F;
  for (; k < d; ++k) {
    tail += xRow[k] * xRow[k];
  }
  return horizontalSumAvx2(_mm256_add_ps(ae, ao)) + tail;
}

inline double sqNormRowAvx2(const double *xRow, std::size_t d) noexcept {
  __m256d a0 = _mm256_setzero_pd();
  __m256d a1 = _mm256_setzero_pd();
  __m256d a2 = _mm256_setzero_pd();
  __m256d a3 = _mm256_setzero_pd();
  std::size_t k = 0;
  for (; k + 16 <= d; k += 16) {
    const __m256d v0 = _mm256_loadu_pd(xRow + k);
    const __m256d v1 = _mm256_loadu_pd(xRow + k + 4);
    const __m256d v2 = _mm256_loadu_pd(xRow + k + 8);
    const __m256d v3 = _mm256_loadu_pd(xRow + k + 12);
    a0 = _mm256_fmadd_pd(v0, v0, a0);
    a1 = _mm256_fmadd_pd(v1, v1, a1);
    a2 = _mm256_fmadd_pd(v2, v2, a2);
    a3 = _mm256_fmadd_pd(v3, v3, a3);
  }
  __m256d ae = _mm256_add_pd(a0, a2);
  __m256d ao = _mm256_add_pd(a1, a3);
  if (k + 8 <= d) {
    const __m256d v0 = _mm256_loadu_pd(xRow + k);
    const __m256d v1 = _mm256_loadu_pd(xRow + k + 4);
    ae = _mm256_fmadd_pd(v0, v0, ae);
    ao = _mm256_fmadd_pd(v1, v1, ao);
    k += 8;
  }
  if (k + 4 <= d) {
    const __m256d v = _mm256_loadu_pd(xRow + k);
    ae = _mm256_fmadd_pd(v, v, ae);
    k += 4;
  }
  double tail = 0.0;
  for (; k < d; ++k) {
    tail += xRow[k] * xRow[k];
  }
  return horizontalSumAvx2(_mm256_add_pd(ae, ao)) + tail;
}

#endif // CLUSTERING_USE_AVX2

template <class T, Layout LX>
inline T sqNormRow(const NDArray<T, 2, LX> &X, std::size_t i) noexcept {
  const std::size_t d = X.dim(1);
#ifdef CLUSTERING_USE_AVX2
  if constexpr (LX == Layout::Contig) {
    if (d >= kAvx2Lanes<T>) {
      const T *xRow = X.data() + (i * d);
      return sqNormRowAvx2(xRow, d);
    }
  }
#endif
  T sum = T{0};
  for (std::size_t k = 0; k < d; ++k) {
    const T v = X(i, k);
    sum += v * v;
  }
  return sum;
}

/**
 * @brief Row-wise sum of squares: `norms(i)` = sum_k X(i, k)^2.
 *
 * Inner reduction mirrors @c sqEuclideanRow: AVX2 when @p LX is @c Layout::Contig and the row
 * fills at least one lane, scalar otherwise. The outer row loop fans out over @p pool when the
 * workload clears @c shouldParallelize; per-row arithmetic is untouched across the fan-out.
 *
 * @tparam T Element type (@c float or @c double).
 * @tparam LX Layout tag of @p X; CTAD-resolved so strided views (e.g. `Z.t()`) bind without
 *         explicit template arguments.
 * @param X Input matrix (n x d).
 * @param norms Rank-1 output of length n; `isMutable()` must be true.
 * @param pool Parallelism injection for the outer row loop.
 */
template <class T, Layout LX>
void rowNormsSq(const NDArray<T, 2, LX> &X, NDArray<T, 1> &norms, Pool pool) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "rowNormsSq<T> requires T to be float or double");

  CLUSTERING_ALWAYS_ASSERT(norms.isMutable());
  CLUSTERING_ALWAYS_ASSERT(norms.dim(0) == X.dim(0));

  const std::size_t n = X.dim(0);
  if (n == 0) {
    return;
  }

  auto runRowRange = [&](std::size_t lo, std::size_t hi) noexcept {
    for (std::size_t i = lo; i < hi; ++i) {
      norms(i) = sqNormRow<T, LX>(X, i);
    }
  };

  if (pool.shouldParallelize(n, 4, 2)) {
    pool.parallelForBlocks(std::size_t{0}, n, std::size_t{0},
                           [&](std::size_t lo, std::size_t hi) { runRowRange(lo, hi); });
  } else {
    runRowRange(0, n);
  }
}

/**
 * @brief Large-path pairwise squared Euclidean via the GEMM identity.
 *
 * Computes `out(i, j)` = ||X(i) - Y(j)||^2 by reconstructing
 * `||x||^2 + ||y||^2 - 2 x . y^T`. The dot-product matrix is evaluated with the public
 * @ref gemm entry at @c alpha = -2 and @c beta = 0; row-norm vectors are produced by
 * @ref rowNormsSq; a final elementwise broadcast adds the norms and clamps to zero.
 *
 * @tparam T Element type (@c float or @c double).
 * @tparam LX Layout tag of @p X; CTAD-resolved.
 * @tparam LY Layout tag of @p Y; CTAD-resolved.
 * @param X Left operand (n x d).
 * @param Y Right operand (m x d).
 * @param out Output matrix (n x m); `isMutable()` must be true.
 * @param pool Parallelism injection; forwarded to @c rowNormsSq and @c gemm and used for the
 *        broadcast-and-clamp sweep.
 */
template <class T, Layout LX, Layout LY>
void pairwiseSqEuclideanGemm(const NDArray<T, 2, LX> &X, const NDArray<T, 2, LY> &Y,
                             NDArray<T, 2> &out, Pool pool) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "pairwiseSqEuclideanGemm<T> requires T to be float or double");

  CLUSTERING_ALWAYS_ASSERT(out.isMutable());
  CLUSTERING_ALWAYS_ASSERT(X.dim(1) == Y.dim(1));
  CLUSTERING_ALWAYS_ASSERT(out.dim(0) == X.dim(0));
  CLUSTERING_ALWAYS_ASSERT(out.dim(1) == Y.dim(0));

  const std::size_t n = X.dim(0);
  const std::size_t m = Y.dim(0);
  if (n == 0 || m == 0) {
    return;
  }

  NDArray<T, 1> xNorms({n});
  NDArray<T, 1> yNorms({m});
  rowNormsSq(X, xNorms, pool);
  rowNormsSq(Y, yNorms, pool);

  gemm(X, Y.t(), out, pool, T{-2}, T{0});

  auto runBroadcastRange = [&](std::size_t lo, std::size_t hi) noexcept {
    for (std::size_t i = lo; i < hi; ++i) {
      const T xi = xNorms(i);
      for (std::size_t j = 0; j < m; ++j) {
        // Cancellation in ||x||^2 + ||y||^2 - 2 x . y can produce tiny negatives when x ~= y;
        // squared distance is non-negative by definition, so clamp.
        const T v = (out(i, j) + xi) + yNorms(j);
        out(i, j) = std::max(v, T{0});
      }
    }
  };

  const std::size_t totalCells = n * m;
  if (pool.shouldParallelize(totalCells, 64, 2)) {
    pool.parallelForBlocks(std::size_t{0}, n, std::size_t{0},
                           [&](std::size_t lo, std::size_t hi) { runBroadcastRange(lo, hi); });
  } else {
    runBroadcastRange(0, n);
  }
}

/**
 * @brief Small-path pairwise squared Euclidean via SIMD accumulation per (i, j) pair.
 *
 * Iterates every row pair and invokes @ref sqEuclideanRow, which picks an AVX2 reduction on
 * contiguous layouts with @c d at least one lane or falls back to a scalar loop. The outer row
 * loop fans out over @p pool when @c shouldParallelize clears; per-cell arithmetic order is
 * untouched across the fan-out so serial and threaded outputs are bit-identical.
 *
 * @tparam T Element type (@c float or @c double).
 * @tparam LX Layout tag of @p X; CTAD-resolved.
 * @tparam LY Layout tag of @p Y; CTAD-resolved.
 * @param X Left operand (n x d).
 * @param Y Right operand (m x d).
 * @param out Output matrix (n x m); `isMutable()` must be true.
 * @param pool Parallelism injection for the outer row loop.
 */
template <class T, Layout LX, Layout LY>
void pairwiseSqEuclideanSimd(const NDArray<T, 2, LX> &X, const NDArray<T, 2, LY> &Y,
                             NDArray<T, 2> &out, Pool pool) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "pairwiseSqEuclideanSimd<T> requires T to be float or double");

  CLUSTERING_ALWAYS_ASSERT(out.isMutable());
  CLUSTERING_ALWAYS_ASSERT(X.dim(1) == Y.dim(1));
  CLUSTERING_ALWAYS_ASSERT(out.dim(0) == X.dim(0));
  CLUSTERING_ALWAYS_ASSERT(out.dim(1) == Y.dim(0));

  const std::size_t n = X.dim(0);
  const std::size_t m = Y.dim(0);
  if (n == 0 || m == 0) {
    return;
  }

  auto runRowRange = [&](std::size_t lo, std::size_t hi) noexcept {
    for (std::size_t i = lo; i < hi; ++i) {
      for (std::size_t j = 0; j < m; ++j) {
        out(i, j) = sqEuclideanRow<T, LX, LY>(X, i, Y, j);
      }
    }
  };

  if (pool.shouldParallelize(n, 4, 2)) {
    pool.parallelForBlocks(std::size_t{0}, n, std::size_t{0},
                           [&](std::size_t lo, std::size_t hi) { runRowRange(lo, hi); });
  } else {
    runRowRange(0, n);
  }
}

} // namespace detail

/**
 * @brief Pairwise squared Euclidean distances between rows of two matrices.
 *
 * Writes `out(i, j)` = sum_k (X(i, k) - Y(j, k))^2 for every row pair. @p out must be
 * mutable-owned and contiguous; shape mismatches trigger a release-active assert. Internally
 * dispatches between a SIMD-per-pair kernel (small workloads) and a GEMM-identity kernel
 * (large workloads) against @c defaults::pairwiseGemmThreshold on @c n*m*d.
 *
 * @tparam T Element type (@c float or @c double).
 * @tparam LX Layout tag of @p X; CTAD-resolved so strided views (e.g. `Z.t()`) bind without
 *         explicit template arguments.
 * @tparam LY Layout tag of @p Y.
 * @param X Left operand (n x d).
 * @param Y Right operand (m x d).
 * @param out Output matrix (n x m). `isMutable()` must be true.
 * @param pool Parallelism injection; forwarded to the selected kernel.
 */
template <class T, Layout LX = Layout::Contig, Layout LY = Layout::Contig>
void pairwiseSqEuclidean(const NDArray<T, 2, LX> &X, const NDArray<T, 2, LY> &Y, NDArray<T, 2> &out,
                         Pool pool) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "pairwiseSqEuclidean<T> requires T to be float or double");

  CLUSTERING_ALWAYS_ASSERT(out.isMutable());
  CLUSTERING_ALWAYS_ASSERT(X.dim(1) == Y.dim(1));
  CLUSTERING_ALWAYS_ASSERT(out.dim(0) == X.dim(0));
  CLUSTERING_ALWAYS_ASSERT(out.dim(1) == Y.dim(0));

  const std::size_t n = X.dim(0);
  const std::size_t m = Y.dim(0);
  if (n == 0 || m == 0) {
    return;
  }

  const std::size_t work = n * m * X.dim(1);
  if (work >= defaults::pairwiseGemmThreshold) {
    detail::pairwiseSqEuclideanGemm(X, Y, out, pool);
  } else {
    detail::pairwiseSqEuclideanSimd(X, Y, out, pool);
  }
}

namespace detail {

/**
 * @brief Test-only: runs the same dispatch as @ref pairwiseSqEuclidean and reports which kernel
 * fired.
 *
 * Shares the public entry's preconditions, workload metric, and branch. Empty inputs short-circuit
 * before the branch is evaluated; the return in that case is @c PairwisePath::Simd by convention,
 * which matches the cheap path any future dispatch refinement would pick for a zero-cell problem.
 *
 * @tparam T Element type (@c float or @c double).
 * @tparam LX Layout tag of @p X; CTAD-resolved.
 * @tparam LY Layout tag of @p Y; CTAD-resolved.
 * @param X Left operand (n x d).
 * @param Y Right operand (m x d).
 * @param out Output matrix (n x m); `isMutable()` must be true.
 * @param pool Parallelism injection; forwarded to the selected kernel.
 * @return Which inner kernel executed.
 */
template <class T, Layout LX = Layout::Contig, Layout LY = Layout::Contig>
PairwisePath pairwiseSqEuclideanWithDispatchInfo(const NDArray<T, 2, LX> &X,
                                                 const NDArray<T, 2, LY> &Y, NDArray<T, 2> &out,
                                                 Pool pool) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "pairwiseSqEuclideanWithDispatchInfo<T> requires T to be float or double");

  CLUSTERING_ALWAYS_ASSERT(out.isMutable());
  CLUSTERING_ALWAYS_ASSERT(X.dim(1) == Y.dim(1));
  CLUSTERING_ALWAYS_ASSERT(out.dim(0) == X.dim(0));
  CLUSTERING_ALWAYS_ASSERT(out.dim(1) == Y.dim(0));

  const std::size_t n = X.dim(0);
  const std::size_t m = Y.dim(0);
  if (n == 0 || m == 0) {
    return PairwisePath::Simd;
  }

  const std::size_t work = n * m * X.dim(1);
  if (work >= defaults::pairwiseGemmThreshold) {
    pairwiseSqEuclideanGemm(X, Y, out, pool);
    return PairwisePath::Gemm;
  }
  pairwiseSqEuclideanSimd(X, Y, out, pool);
  return PairwisePath::Simd;
}

/**
 * @brief Runtime predicate: true when the fused AVX2 threshold path is eligible.
 *
 * Dispatch criteria (all must hold):
 *   - @c CLUSTERING_USE_AVX2 is defined and @c T is @c float.
 *   - @p X and @p Y are @c Layout::Contig.
 *   - @p X and @p Y are runtime 32-byte aligned (the AVX2 microkernel issues aligned loads).
 *   - @p d is non-zero, at most @c detail::kThresholdMaxD, and at least @c 8 (one AVX2
 *     lane's worth of features, below which the blocked packer is net-negative).
 *   - @p n and @p m are non-zero.
 */
template <class T, Layout LX, Layout LY>
bool canUseFusedThreshold(const NDArray<T, 2, LX> &X, const NDArray<T, 2, LY> &Y) noexcept {
#ifdef CLUSTERING_USE_AVX2
  if constexpr (std::is_same_v<T, float> && LX == Layout::Contig && LY == Layout::Contig) {
    const std::size_t n = X.dim(0);
    const std::size_t m = Y.dim(0);
    const std::size_t d = X.dim(1);
    if (n == 0 || m == 0 || d == 0) {
      return false;
    }
    if (d < 8 || d > kThresholdMaxD) {
      return false;
    }
    if (!X.template isAligned<32>() || !Y.template isAligned<32>()) {
      return false;
    }
    return true;
  } else {
    (void)X;
    (void)Y;
    return false;
  }
#else
  (void)X;
  (void)Y;
  return false;
#endif
}

/**
 * @brief Materialized fallback for the thresholded-emit API: compute each pair's squared
 *        distance via @ref sqEuclideanRow and walk survivors.
 *
 * Used when the fused-path eligibility check rejects (strided view, wrong type, tiny d,
 * AVX2 off). Iterates in global `(row, col)` ascending order so @p sink fires row-major --
 * a tighter guarantee than the fused path gives. No intermediate `(n x m)` tile is
 * materialized: callers with small @p n (e.g. single-seed range queries) avoid per-call heap
 * traffic that a materialized-then-mask path would incur.
 */
template <class T, Layout LX, Layout LY, class Emit>
  requires std::invocable<Emit &, std::size_t, std::size_t>
void pairwiseSqEuclideanThresholdedMaterialized(const NDArray<T, 2, LX> &X,
                                                const NDArray<T, 2, LY> &Y, T radiusSq, Pool pool,
                                                Emit &&sink) {
  const std::size_t n = X.dim(0);
  const std::size_t m = Y.dim(0);
  if (n == 0 || m == 0) {
    return;
  }

  auto runRowRange = [&](std::size_t lo, std::size_t hi) {
    for (std::size_t i = lo; i < hi; ++i) {
      for (std::size_t j = 0; j < m; ++j) {
        const T distSq = sqEuclideanRow<T, LX, LY>(X, i, Y, j);
        if (distSq <= radiusSq) {
          sink(i, j);
        }
      }
    }
  };

  // Only fan out across rows: column emit within a row is order-sensitive and consumers rely
  // on the per-row contract. Parallelism at the seed (row) level is safe because each row's
  // emits land in a distinct key space, but the caller owns thread-safety of @p sink.
  if (pool.shouldParallelize(n * m, 64, 2)) {
    pool.parallelForBlocks(std::size_t{0}, n, std::size_t{0},
                           [&](std::size_t lo, std::size_t hi) { runRowRange(lo, hi); });
  } else {
    runRowRange(0, n);
  }
}

} // namespace detail

/**
 * @brief Emit every row pair (i, j) whose squared Euclidean distance is at most @p radiusSq.
 *
 * Dispatches between a fused AVX2 tile kernel that streams survivors directly out of the
 * microkernel epilogue (no materialized `(n x m)` tile) and a materialized fallback
 * (@ref pairwiseSqEuclidean plus a scalar survivor scan). The fused path fires @p sink in
 * row-major order within each tile; the materialized path fires globally row-major. Both
 * paths invoke @p sink exactly once per surviving cell.
 *
 * @tparam T    Element type (@c float or @c double).
 * @tparam LX   Layout tag of @p X.
 * @tparam LY   Layout tag of @p Y.
 * @tparam Emit @c std::invocable<std::size_t, std::size_t> callable.
 * @param X        Left operand (n x d).
 * @param Y        Right operand (m x d).
 * @param radiusSq Non-negative squared radius; interpreted as @c r*r so callers already
 *                 squaring the radius avoid a redundant multiplication.
 * @param pool     Parallelism injection forwarded to the selected path.
 * @param sink     Callback invoked for each surviving `(row, col)` pair; row indexes into
 *                 @p X, col indexes into @p Y. The caller owns thread-safety of @p sink if
 *                 @p pool is non-serial.
 */
template <class T, Layout LX = Layout::Contig, Layout LY = Layout::Contig, class Emit>
  requires std::invocable<Emit &, std::size_t, std::size_t>
void pairwiseSqEuclideanThresholded(const NDArray<T, 2, LX> &X, const NDArray<T, 2, LY> &Y,
                                    T radiusSq, Pool pool, Emit &&sink) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "pairwiseSqEuclideanThresholded<T> requires T to be float or double");
  CLUSTERING_ALWAYS_ASSERT(X.dim(1) == Y.dim(1));

  const std::size_t n = X.dim(0);
  const std::size_t m = Y.dim(0);
  if (n == 0 || m == 0) {
    return;
  }

#ifdef CLUSTERING_USE_AVX2
  if constexpr (std::is_same_v<T, float> && LX == Layout::Contig && LY == Layout::Contig) {
    if (detail::canUseFusedThreshold(X, Y)) {
      NDArray<T, 1> xNorms({n});
      NDArray<T, 1> yNorms({m});
      detail::rowNormsSq(X, xNorms, pool);
      detail::rowNormsSq(Y, yNorms, pool);
      detail::pairwiseThresholdOuterAvx2F32(X, Y, xNorms, yNorms, radiusSq, pool, sink);
      return;
    }
  }
#endif

  detail::pairwiseSqEuclideanThresholdedMaterialized(X, Y, radiusSq, pool, sink);
}

/**
 * @brief Symmetric variant of @ref pairwiseSqEuclideanThresholded for the `X == Y` case.
 *
 * Adjacency over a single point cloud is symmetric: `||x_i - x_j||^2` = `||x_j - x_i||^2`,
 * so half the `(i, j)` pairs the general entry would compute are mirrors of the other half.
 * This entry skips the lower-triangular work entirely and invokes @p sink exactly once per
 * surviving upper-triangular cell, with `row <= col` always. The caller is responsible for
 * any mirror push (typically `adj[row]`.push(col) plus `adj[col]`.push(row) when
 * `row != col`), which keeps the kernel agnostic to the consumer's adjacency layout.
 *
 * Falls back to a scalar materialised path that walks only `j >= i` when the AVX2 fast path
 * is ineligible (wrong type, strided view, tiny @c d, AVX2 off).
 *
 * @tparam T    Element type (@c float or @c double).
 * @tparam LX   Layout tag of @p X.
 * @tparam Emit @c std::invocable<std::size_t, std::size_t> callable.
 * @param X        Point matrix (n x d).
 * @param radiusSq Non-negative squared radius; interpreted as @c r*r.
 * @param pool     Parallelism injection forwarded to the selected path.
 * @param sink     Callback invoked once per upper-triangular surviving `(row, col)` with
 *                 `row <= col`; the caller mirrors as needed.
 */
template <class T, Layout LX = Layout::Contig, class Emit>
  requires std::invocable<Emit &, std::size_t, std::size_t>
void pairwiseSqEuclideanThresholdedSymmetric(const NDArray<T, 2, LX> &X, T radiusSq, Pool pool,
                                             Emit &&sink) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "pairwiseSqEuclideanThresholdedSymmetric<T> requires T to be float or double");

  const std::size_t n = X.dim(0);
  if (n == 0) {
    return;
  }

#ifdef CLUSTERING_USE_AVX2
  if constexpr (std::is_same_v<T, float> && LX == Layout::Contig) {
    if (detail::canUseFusedThreshold(X, X)) {
      NDArray<T, 1> xNorms({n});
      detail::rowNormsSq(X, xNorms, pool);
      // The quantized filter declines degenerate scales (wide-range data whose quantization
      // slack would swallow the pruning); the f32 sweep then covers the call.
      if (detail::pairwiseThresholdOuterAvx2I16FilteredSymmetric(X, xNorms, radiusSq, pool, sink)) {
        return;
      }
      detail::pairwiseThresholdOuterAvx2F32Symmetric(X, xNorms, radiusSq, pool, sink);
      return;
    }
  }
#endif

  // Scalar fallback: walk only j >= i and forward each surviving upper-triangular cell to the
  // caller. Mirrors the @c pairwiseSqEuclideanThresholdedMaterialized contract for the
  // non-symmetric case; the caller's emit is responsible for any adj-side mirror push.
  auto runRowRange = [&](std::size_t lo, std::size_t hi) {
    for (std::size_t i = lo; i < hi; ++i) {
      for (std::size_t j = i; j < n; ++j) {
        const T distSq = detail::sqEuclideanRow<T, LX, LX>(X, i, X, j);
        if (distSq <= radiusSq) {
          sink(i, j);
        }
      }
    }
  };

  if (pool.shouldParallelize(n * n / 2, 64, 2)) {
    pool.parallelForBlocks(std::size_t{0}, n, std::size_t{0},
                           [&](std::size_t lo, std::size_t hi) { runRowRange(lo, hi); });
  } else {
    runRowRange(0, n);
  }
}

} // namespace clustering::math
