#pragma once

#include <cstddef>

#ifdef CLUSTERING_USE_AVX2
#include <immintrin.h>

#include <cmath>

namespace clustering::math::distance::detail {

inline float hsumAvx2F32(__m256 v) noexcept {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

inline double hsumAvx2F64(__m256d v) noexcept {
  const __m128d lo = _mm256_castpd256_pd128(v);
  const __m128d hi = _mm256_extractf128_pd(v, 1);
  const __m128d s = _mm_add_pd(lo, hi);
  return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

/**
 * @brief Squared Euclidean distance between two f32 vectors via AVX2+FMA.
 *
 * Processes 32 lanes per iteration across four independent FMA chains to hide FMA latency,
 * drains any 8-lane remainder, and finishes trailing elements in scalar. Uses a shuffle-based
 * horizontal reduction instead of `vhaddps`.
 *
 * Precondition: @p a and @p b must be 32-byte aligned. @c _mm256_load_ps on a misaligned pointer
 * is undefined behavior. The public @c pointwiseSq entry runtime-checks both operands before
 * dispatching here.
 *
 * @param a First vector (32-byte aligned, @p n elements).
 * @param b Second vector (32-byte aligned, @p n elements).
 * @param n Number of elements in @p a and @p b.
 * @return `sum_{i=0..n-1}` (a[i] - b[i])^2 as @c float.
 */
inline float sqEuclideanAvx2F32(const float *__restrict a, const float *__restrict b,
                                std::size_t n) noexcept {
  __m256 sum0 = _mm256_setzero_ps();
  __m256 sum1 = _mm256_setzero_ps();
  __m256 sum2 = _mm256_setzero_ps();
  __m256 sum3 = _mm256_setzero_ps();

  std::size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256 d0 = _mm256_sub_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i));
    const __m256 d1 = _mm256_sub_ps(_mm256_load_ps(a + i + 8), _mm256_load_ps(b + i + 8));
    const __m256 d2 = _mm256_sub_ps(_mm256_load_ps(a + i + 16), _mm256_load_ps(b + i + 16));
    const __m256 d3 = _mm256_sub_ps(_mm256_load_ps(a + i + 24), _mm256_load_ps(b + i + 24));
    sum0 = _mm256_fmadd_ps(d0, d0, sum0);
    sum1 = _mm256_fmadd_ps(d1, d1, sum1);
    sum2 = _mm256_fmadd_ps(d2, d2, sum2);
    sum3 = _mm256_fmadd_ps(d3, d3, sum3);
  }
  __m256 sumVec = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
  for (; i + 8 <= n; i += 8) {
    const __m256 diff = _mm256_sub_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i));
    sumVec = _mm256_fmadd_ps(diff, diff, sumVec);
  }

  float residualSum = 0.0F;
  for (; i < n; ++i) {
    const float diff = a[i] - b[i];
    residualSum += diff * diff;
  }

  return hsumAvx2F32(sumVec) + residualSum;
}

/**
 * @brief Squared Euclidean distance between two f64 vectors via AVX2+FMA.
 *
 * Precondition: @p a and @p b must be 32-byte aligned.
 */
inline double sqEuclideanAvx2F64(const double *__restrict a, const double *__restrict b,
                                 std::size_t n) noexcept {
  __m256d sum0 = _mm256_setzero_pd();
  __m256d sum1 = _mm256_setzero_pd();
  __m256d sum2 = _mm256_setzero_pd();
  __m256d sum3 = _mm256_setzero_pd();

  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256d d0 = _mm256_sub_pd(_mm256_load_pd(a + i), _mm256_load_pd(b + i));
    const __m256d d1 = _mm256_sub_pd(_mm256_load_pd(a + i + 4), _mm256_load_pd(b + i + 4));
    const __m256d d2 = _mm256_sub_pd(_mm256_load_pd(a + i + 8), _mm256_load_pd(b + i + 8));
    const __m256d d3 = _mm256_sub_pd(_mm256_load_pd(a + i + 12), _mm256_load_pd(b + i + 12));
    sum0 = _mm256_fmadd_pd(d0, d0, sum0);
    sum1 = _mm256_fmadd_pd(d1, d1, sum1);
    sum2 = _mm256_fmadd_pd(d2, d2, sum2);
    sum3 = _mm256_fmadd_pd(d3, d3, sum3);
  }
  __m256d sumVec = _mm256_add_pd(_mm256_add_pd(sum0, sum1), _mm256_add_pd(sum2, sum3));
  for (; i + 4 <= n; i += 4) {
    const __m256d diff = _mm256_sub_pd(_mm256_load_pd(a + i), _mm256_load_pd(b + i));
    sumVec = _mm256_fmadd_pd(diff, diff, sumVec);
  }

  double residualSum = 0.0;
  for (; i < n; ++i) {
    const double diff = a[i] - b[i];
    residualSum += diff * diff;
  }

  return hsumAvx2F64(sumVec) + residualSum;
}

/**
 * @brief Manhattan (L1) distance between two f32 vectors via AVX2.
 *
 * Precondition: @p a and @p b must be 32-byte aligned.
 */
inline float manhattanAvx2F32(const float *__restrict a, const float *__restrict b,
                              std::size_t n) noexcept {
  const __m256 signMask = _mm256_set1_ps(-0.0F);
  __m256 sum0 = _mm256_setzero_ps();
  __m256 sum1 = _mm256_setzero_ps();
  __m256 sum2 = _mm256_setzero_ps();
  __m256 sum3 = _mm256_setzero_ps();

  std::size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256 d0 = _mm256_sub_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i));
    const __m256 d1 = _mm256_sub_ps(_mm256_load_ps(a + i + 8), _mm256_load_ps(b + i + 8));
    const __m256 d2 = _mm256_sub_ps(_mm256_load_ps(a + i + 16), _mm256_load_ps(b + i + 16));
    const __m256 d3 = _mm256_sub_ps(_mm256_load_ps(a + i + 24), _mm256_load_ps(b + i + 24));
    sum0 = _mm256_add_ps(sum0, _mm256_andnot_ps(signMask, d0));
    sum1 = _mm256_add_ps(sum1, _mm256_andnot_ps(signMask, d1));
    sum2 = _mm256_add_ps(sum2, _mm256_andnot_ps(signMask, d2));
    sum3 = _mm256_add_ps(sum3, _mm256_andnot_ps(signMask, d3));
  }
  __m256 sumVec = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
  for (; i + 8 <= n; i += 8) {
    const __m256 diff = _mm256_sub_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i));
    sumVec = _mm256_add_ps(sumVec, _mm256_andnot_ps(signMask, diff));
  }

  float residualSum = 0.0F;
  for (; i < n; ++i) {
    const float diff = a[i] - b[i];
    residualSum += diff < 0.0F ? -diff : diff;
  }

  return hsumAvx2F32(sumVec) + residualSum;
}

/**
 * @brief Cosine distance between two f32 vectors via single-pass AVX2+FMA.
 *
 * Precondition: @p a and @p b must be 32-byte aligned.
 */
inline float cosineAvx2F32(const float *__restrict a, const float *__restrict b,
                           std::size_t n) noexcept {
  __m256 dot0 = _mm256_setzero_ps();
  __m256 dot1 = _mm256_setzero_ps();
  __m256 na0 = _mm256_setzero_ps();
  __m256 na1 = _mm256_setzero_ps();
  __m256 nb0 = _mm256_setzero_ps();
  __m256 nb1 = _mm256_setzero_ps();

  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256 va0 = _mm256_load_ps(a + i);
    const __m256 vb0 = _mm256_load_ps(b + i);
    const __m256 va1 = _mm256_load_ps(a + i + 8);
    const __m256 vb1 = _mm256_load_ps(b + i + 8);
    dot0 = _mm256_fmadd_ps(va0, vb0, dot0);
    na0 = _mm256_fmadd_ps(va0, va0, na0);
    nb0 = _mm256_fmadd_ps(vb0, vb0, nb0);
    dot1 = _mm256_fmadd_ps(va1, vb1, dot1);
    na1 = _mm256_fmadd_ps(va1, va1, na1);
    nb1 = _mm256_fmadd_ps(vb1, vb1, nb1);
  }
  __m256 dotVec = _mm256_add_ps(dot0, dot1);
  __m256 naVec = _mm256_add_ps(na0, na1);
  __m256 nbVec = _mm256_add_ps(nb0, nb1);
  for (; i + 8 <= n; i += 8) {
    const __m256 va = _mm256_load_ps(a + i);
    const __m256 vb = _mm256_load_ps(b + i);
    dotVec = _mm256_fmadd_ps(va, vb, dotVec);
    naVec = _mm256_fmadd_ps(va, va, naVec);
    nbVec = _mm256_fmadd_ps(vb, vb, nbVec);
  }

  float dot = hsumAvx2F32(dotVec);
  float na = hsumAvx2F32(naVec);
  float nb = hsumAvx2F32(nbVec);
  for (; i < n; ++i) {
    const float ai = a[i];
    const float bi = b[i];
    dot += ai * bi;
    na += ai * ai;
    nb += bi * bi;
  }

  if (na == 0.0F || nb == 0.0F) {
    return 1.0F;
  }
  return 1.0F - (dot / std::sqrt(na * nb));
}

} // namespace clustering::math::distance::detail

#endif // CLUSTERING_USE_AVX2
