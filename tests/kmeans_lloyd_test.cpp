#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "clustering/kmeans.h"
#include "clustering/kmeans/policy/lloyd_fused_gemm.h"
#include "clustering/math/defaults.h"
#include "clustering/math/thread.h"
#include "clustering/ndarray.h"

using clustering::KMeans;
using clustering::NDArray;

namespace {

// Generate isotropic-gaussian blobs separable at sigma << inter-center distance. The first
// returned array is the data matrix; the second is the truth label per point, so label recovery
// can be scored up to cluster-permutation via majority vote.
struct Blobs {
  NDArray<float, 2> X;
  std::vector<std::int32_t> truth;
};

Blobs makeBlobs(std::size_t n, std::size_t d, std::size_t k, float sigma, std::uint32_t seed) {
  NDArray<float, 2> X({n, d});
  std::vector<std::int32_t> truth(n, 0);
  std::mt19937 gen(seed);

  // Place cluster centers along the first axis at {0, 50, 100, ...} so every pair is at least
  // 50 apart -- orders of magnitude above sigma = 0.5 so the blobs are cleanly separable.
  std::vector<std::vector<float>> centers(k, std::vector<float>(d, 0.0F));
  for (std::size_t c = 0; c < k; ++c) {
    centers[c][0] = static_cast<float>(c * 50);
  }

  std::normal_distribution<float> noise(0.0F, sigma);
  std::uniform_int_distribution<std::int32_t> pickCluster(0, static_cast<std::int32_t>(k) - 1);
  for (std::size_t i = 0; i < n; ++i) {
    const std::int32_t c = pickCluster(gen);
    truth[i] = c;
    for (std::size_t t = 0; t < d; ++t) {
      X(i, t) = centers[static_cast<std::size_t>(c)][t] + noise(gen);
    }
  }

  return Blobs{.X = std::move(X), .truth = std::move(truth)};
}

// Score cluster-permutation-invariant purity: for each predicted cluster, count its most common
// truth label; sum majority counts / n. At perfect recovery this is 1.0.
double purity(const NDArray<std::int32_t, 1> &pred, const std::vector<std::int32_t> &truth,
              std::size_t k) {
  const std::size_t n = pred.dim(0);
  std::vector<std::vector<std::size_t>> confusion(k, std::vector<std::size_t>(k, 0));
  for (std::size_t i = 0; i < n; ++i) {
    const auto p = static_cast<std::size_t>(pred(i));
    const auto tLabel = static_cast<std::size_t>(truth[i]);
    ++confusion[p][tLabel];
  }
  std::size_t majority = 0;
  for (std::size_t p = 0; p < k; ++p) {
    majority += *std::max_element(confusion[p].begin(), confusion[p].end());
  }
  return static_cast<double>(majority) / static_cast<double>(n);
}

// Reference Lloyd: textbook assignment / update with uniform-random init. Used to gate inertia
// within 1% of the best of 3 independent seeds.
double referenceLloydInertia(const NDArray<float, 2> &X, std::size_t k, std::uint64_t seed,
                             std::size_t maxIter) {
  const std::size_t n = X.dim(0);
  const std::size_t d = X.dim(1);
  std::mt19937_64 gen(seed);
  std::uniform_int_distribution<std::size_t> pick(0, n - 1);

  std::vector<float> centroids(k * d, 0.0F);
  std::vector<bool> chosen(n, false);
  for (std::size_t c = 0; c < k; ++c) {
    std::size_t idx = pick(gen);
    while (chosen[idx]) {
      idx = pick(gen);
    }
    chosen[idx] = true;
    for (std::size_t t = 0; t < d; ++t) {
      centroids[(c * d) + t] = X(idx, t);
    }
  }

  std::vector<std::size_t> labels(n, 0);
  std::vector<float> sums(k * d, 0.0F);
  std::vector<std::size_t> counts(k, 0);

  for (std::size_t iter = 0; iter < maxIter; ++iter) {
    for (std::size_t i = 0; i < n; ++i) {
      std::size_t best = 0;
      float bestVal = std::numeric_limits<float>::infinity();
      for (std::size_t c = 0; c < k; ++c) {
        float s = 0.0F;
        for (std::size_t t = 0; t < d; ++t) {
          const float diff = X(i, t) - centroids[(c * d) + t];
          s += diff * diff;
        }
        if (s < bestVal) {
          bestVal = s;
          best = c;
        }
      }
      labels[i] = best;
    }

    std::fill(sums.begin(), sums.end(), 0.0F);
    std::fill(counts.begin(), counts.end(), 0U);
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t c = labels[i];
      ++counts[c];
      for (std::size_t t = 0; t < d; ++t) {
        sums[(c * d) + t] += X(i, t);
      }
    }
    for (std::size_t c = 0; c < k; ++c) {
      if (counts[c] == 0) {
        continue;
      }
      const float inv = 1.0F / static_cast<float>(counts[c]);
      for (std::size_t t = 0; t < d; ++t) {
        centroids[(c * d) + t] = sums[(c * d) + t] * inv;
      }
    }
  }

  double total = 0.0;
  double comp = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t c = labels[i];
    double s = 0.0;
    for (std::size_t t = 0; t < d; ++t) {
      const double diff =
          static_cast<double>(X(i, t)) - static_cast<double>(centroids[(c * d) + t]);
      s += diff * diff;
    }
    const double y = s - comp;
    const double tt = total + y;
    comp = (tt - total) - y;
    total = tt;
  }
  return total;
}

template <class T>
void expectLabelsAndInertiaMatchBruteForce(const NDArray<T, 2> &X, const NDArray<T, 2> &centroids,
                                           const NDArray<std::int32_t, 1> &labels, double inertia) {
  const std::size_t n = X.dim(0);
  const std::size_t d = X.dim(1);
  const std::size_t k = centroids.dim(0);
  ASSERT_EQ(labels.dim(0), n);
  ASSERT_EQ(centroids.dim(1), d);

  double refInertia = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    T bestVal = std::numeric_limits<T>::infinity();
    std::int32_t bestIdx = 0;
    for (std::size_t j = 0; j < k; ++j) {
      T s = T{0};
      for (std::size_t t = 0; t < d; ++t) {
        const T diff = X(i, t) - centroids(j, t);
        s += diff * diff;
      }
      if (s < bestVal) {
        bestVal = s;
        bestIdx = static_cast<std::int32_t>(j);
      }
    }
    const std::int32_t lbl = labels(i);
    EXPECT_GE(lbl, 0);
    EXPECT_LT(static_cast<std::size_t>(lbl), k);
    EXPECT_EQ(lbl, bestIdx) << "i=" << i;
    refInertia += static_cast<double>(bestVal);
  }
  EXPECT_TRUE(std::isfinite(inertia));
  EXPECT_GE(inertia, 0.0);
  EXPECT_NEAR(inertia, refInertia, std::max(1.0, refInertia) * 1e-5);
}

// Checks a fit against a brute-force pass over its own centroids. Distances are compared with a
// relative tolerance because exact labels can differ on near ties. Points that fail are counted,
// so a broken fit reports one failure and not one per point.
void expectAssignedDistancesNearBest(const NDArray<float, 2> &X, const KMeans<float> &km,
                                     std::size_t k) {
  const std::size_t n = X.dim(0);
  const std::size_t d = X.dim(1);
  const auto &centroids = km.centroids();
  const auto &labels = km.labels();
  ASSERT_EQ(centroids.dim(0), k);
  ASSERT_EQ(centroids.dim(1), d);
  ASSERT_EQ(labels.dim(0), n);

  double refInertia = 0.0;
  std::size_t tooFar = 0;
  std::size_t firstTooFar = n;
  for (std::size_t i = 0; i < n; ++i) {
    const std::int32_t lbl = labels(i);
    ASSERT_GE(lbl, 0) << "i=" << i;
    ASSERT_LT(static_cast<std::size_t>(lbl), k) << "i=" << i;

    double bestDistSq = std::numeric_limits<double>::infinity();
    double assignedDistSq = 0.0;
    for (std::size_t j = 0; j < k; ++j) {
      double s = 0.0;
      for (std::size_t t = 0; t < d; ++t) {
        const double diff = static_cast<double>(X(i, t)) - static_cast<double>(centroids(j, t));
        s += diff * diff;
      }
      if (s < bestDistSq) {
        bestDistSq = s;
      }
      if (static_cast<std::size_t>(lbl) == j) {
        assignedDistSq = s;
      }
    }
    if (assignedDistSq > (bestDistSq * (1.0 + 1e-4)) + 1e-5) {
      ++tooFar;
      firstTooFar = std::min(firstTooFar, i);
    }
    refInertia += bestDistSq;
  }
  EXPECT_EQ(tooFar, 0U) << "first at i=" << firstTooFar;
  EXPECT_TRUE(std::isfinite(km.inertia()));
  EXPECT_GE(km.inertia(), 0.0);
  EXPECT_NEAR(km.inertia(), refInertia, std::max(1.0, refInertia) * 1e-4);
}

// At an exact fixed point every centroid is the mean of the points that carry its label. A
// scatter pass that skips or repeats a row breaks this, and the nearest-centroid check does not
// see it, because the labels still agree with the centroids.
void expectCentroidsAreClusterMeans(const NDArray<float, 2> &X, const KMeans<float> &km,
                                    std::size_t k) {
  const std::size_t n = X.dim(0);
  const std::size_t d = X.dim(1);
  const auto &centroids = km.centroids();
  const auto &labels = km.labels();
  ASSERT_EQ(centroids.dim(0), k);
  ASSERT_EQ(centroids.dim(1), d);
  ASSERT_EQ(labels.dim(0), n);

  std::vector<double> sums(k * d, 0.0);
  std::vector<std::size_t> counts(k, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const std::int32_t lbl = labels(i);
    ASSERT_GE(lbl, 0) << "i=" << i;
    const auto c = static_cast<std::size_t>(lbl);
    ASSERT_LT(c, k) << "i=" << i;
    ++counts[c];
    for (std::size_t t = 0; t < d; ++t) {
      sums[(c * d) + t] += static_cast<double>(X(i, t));
    }
  }
  for (std::size_t c = 0; c < k; ++c) {
    ASSERT_GT(counts[c], 0U) << "c=" << c;
    for (std::size_t t = 0; t < d; ++t) {
      const double mean = sums[(c * d) + t] / static_cast<double>(counts[c]);
      EXPECT_NEAR(static_cast<double>(centroids(c, t)), mean, 1e-4) << "c=" << c << " t=" << t;
    }
  }
}

} // namespace

// Exercises the Elkan prune path (d > pairwiseArgminMaxD and k > kHamerlyMaxK). At this shape
// the bound matrix is @c n * k floats, populated on the first full assignment and maintained
// across iterations. Recovery of well-separated blobs is the correctness gate.
TEST(KMeansEndToEnd, ElkanPathRecoversBlobs) {
  constexpr std::size_t n = 600;
  constexpr std::size_t d = 128;
  constexpr std::size_t k = 80;
  const Blobs b = makeBlobs(n, d, k, 0.5F, 99U);

  KMeans<float> km(k, 16);
  km.run(b.X, 100, 1e-4F, 5U);

  EXPECT_EQ(km.labels().dim(0), n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::int32_t lbl = km.labels()(i);
    EXPECT_GE(lbl, 0);
    EXPECT_LT(static_cast<std::size_t>(lbl), k);
  }
  EXPECT_TRUE(std::isfinite(km.inertia()));
  EXPECT_GT(purity(km.labels(), b.truth, k), 0.95);
}

TEST(KMeansLloydPartition, CitorStyleBlockStartsRoundTripToSlots) {
  constexpr std::size_t n = 5000;
  constexpr std::size_t desired = 16;
  const clustering::kmeans::detail::BlockPartition part(0, n, desired);

  ASSERT_EQ(part.num_blocks, desired);
  for (std::size_t slot = 0; slot < part.num_blocks; ++slot) {
    const std::size_t lo = (n * slot) / part.num_blocks;
    const std::size_t hi = (n * (slot + 1)) / part.num_blocks;
    ASSERT_LT(lo, hi);
    EXPECT_EQ(part.blockIndexOf(lo), slot);
    EXPECT_EQ(part.blockIndexOf(hi - 1), slot);
  }
}

TEST(KMeansEndToEnd, RecoversTruthLabelsOnBlobs) {
  constexpr std::size_t n = 600;
  constexpr std::size_t d = 8;
  constexpr std::size_t k = 5;
  const Blobs b = makeBlobs(n, d, k, 0.5F, 42U);

  KMeans<float> km(k, 2);
  km.run(b.X, 100, 1e-4F, 123U);

  EXPECT_EQ(km.labels().dim(0), n);
  EXPECT_EQ(km.centroids().dim(0), k);
  EXPECT_EQ(km.centroids().dim(1), d);
  for (std::size_t i = 0; i < n; ++i) {
    const std::int32_t lbl = km.labels()(i);
    EXPECT_GE(lbl, 0);
    EXPECT_LT(static_cast<std::size_t>(lbl), k);
  }
  EXPECT_GT(purity(km.labels(), b.truth, k), 0.95);
}

TEST(KMeansEndToEnd, InertiaWithinOnePercentOfReferenceBestOfThree) {
  constexpr std::size_t n = 800;
  constexpr std::size_t d = 12;
  constexpr std::size_t k = 6;
  const Blobs b = makeBlobs(n, d, k, 0.8F, 7U);

  KMeans<float> km(k, 2);
  km.run(b.X, 300, 1e-4F, 11U);
  const double ours = km.inertia();

  double refBest = std::numeric_limits<double>::infinity();
  for (const std::uint64_t s : {1ULL, 2ULL, 3ULL}) {
    refBest = std::min(refBest, referenceLloydInertia(b.X, k, s, 300));
  }

  double oursBest = ours;
  for (const std::uint64_t s : {101ULL, 202ULL, 303ULL}) {
    KMeans<float> km2(k, 2);
    km2.run(b.X, 300, 1e-4F, s);
    oursBest = std::min(oursBest, km2.inertia());
  }
  const double gate = 1.01 * std::min(oursBest, refBest);
  EXPECT_LE(ours, gate) << "ours=" << ours << " oursBest=" << oursBest << " refBest=" << refBest;
}

TEST(KMeansEndToEnd, KEqualsOneProducesMeanCentroid) {
  constexpr std::size_t n = 100;
  constexpr std::size_t d = 4;
  NDArray<float, 2> X({n, d});
  std::mt19937 gen(17U);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::array<double, d> sum{};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t t = 0; t < d; ++t) {
      const float v = dist(gen);
      X(i, t) = v;
      sum[t] += static_cast<double>(v);
    }
  }
  KMeans<float> km(1, 1);
  km.run(X, 50, 1e-4F, 99U);
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_EQ(km.labels()(i), 0);
  }
  for (std::size_t t = 0; t < d; ++t) {
    const auto expected = static_cast<float>(sum[t] / static_cast<double>(n));
    EXPECT_NEAR(km.centroids()(0, t), expected, 1e-4F);
  }
}

TEST(KMeansEndToEnd, KEqualsNGivesZeroInertia) {
  constexpr std::size_t n = 16;
  constexpr std::size_t d = 3;
  NDArray<float, 2> X({n, d});
  std::mt19937 gen(23U);
  std::uniform_real_distribution<float> dist(-5.0F, 5.0F);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t t = 0; t < d; ++t) {
      X(i, t) = dist(gen);
    }
  }
  KMeans<float> km(n, 1);
  km.run(X, 300, 1e-6F, 5U);
  EXPECT_LE(km.inertia(), 1e-4);
  std::vector<std::int32_t> seen(n, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const std::int32_t l = km.labels()(i);
    ASSERT_GE(l, 0);
    ASSERT_LT(static_cast<std::size_t>(l), n);
    ++seen[static_cast<std::size_t>(l)];
  }
  for (const std::int32_t s : seen) {
    EXPECT_EQ(s, 1);
  }
}

TEST(KMeansEndToEndDeathTest, KGreaterThanNAborts) {
  NDArray<float, 2> X({4, 2});
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t t = 0; t < 2; ++t) {
      X(i, t) = static_cast<float>(i);
    }
  }
  KMeans<float> km(8, 1);
  EXPECT_DEATH({ km.run(X, 10, 1e-4F, 0U); }, "clustering: always-assert failed");
}

TEST(KMeansEndToEnd, ReuseAcrossCallsDifferentSeeds) {
  constexpr std::size_t n = 400;
  constexpr std::size_t d = 6;
  constexpr std::size_t k = 4;
  const Blobs b = makeBlobs(n, d, k, 1.2F, 101U);

  KMeans<float> km(k, 2);
  km.run(b.X, 100, 1e-4F, 1U);
  const double i1 = km.inertia();
  const std::vector<std::int32_t> l1(km.labels().data(), km.labels().data() + n);

  km.run(b.X, 100, 1e-4F, 2U);
  const double i2 = km.inertia();
  const std::vector<std::int32_t> l2(km.labels().data(), km.labels().data() + n);

  km.run(b.X, 100, 1e-4F, 3U);
  const double i3 = km.inertia();

  // Different seeds land on different init sequences; at least two of three inertia values
  // should differ (with three reasonable blobs all three usually land on the same optimum, so
  // assert that at least the internal labels vector differs across runs).
  EXPECT_FALSE(l1 == l2 && i1 == i2 && i2 == i3);
  EXPECT_TRUE(std::isfinite(i1));
  EXPECT_TRUE(std::isfinite(i2));
  EXPECT_TRUE(std::isfinite(i3));
}

TEST(KMeansEndToEnd, AdversarialEmptyClusterReseed) {
  // n=16, k=12 with near-duplicated points forces multiple clusters to collapse; the reseed
  // policy must redistribute without looping indefinitely. Stage four clusters worth of
  // coincident rows plus 12 slightly perturbed ones so at least k distinct donors exist.
  constexpr std::size_t n = 16;
  constexpr std::size_t d = 3;
  constexpr std::size_t k = 12;
  NDArray<float, 2> X({n, d});
  for (std::size_t i = 0; i < n; ++i) {
    const auto mode = static_cast<float>(i % 4);
    const auto perturb = static_cast<float>(i) * 1e-3F; // enough to separate the 16 rows.
    for (std::size_t t = 0; t < d; ++t) {
      X(i, t) = mode + perturb;
    }
  }

  KMeans<float> km(k, 1);
  km.run(X, 50, 1e-4F, 0U);
  EXPECT_LE(km.nIter(), 50U);
  std::vector<std::int32_t> counts(k, 0);
  for (std::size_t i = 0; i < n; ++i) {
    ++counts[static_cast<std::size_t>(km.labels()(i))];
  }
  for (const std::int32_t c : counts) {
    EXPECT_GE(c, 1);
  }
}

// Pins the sklearn-compatible tol semantic: on data with variance O(1), tol=1e-4 converges in
// far fewer than maxIter iterations. Under the earlier raw-L2-shift convention the internal
// threshold was tol*tol = 1e-8 which, on typical blob data, required hundreds of iterations;
// the variance-scaled threshold follows sklearn's _tolerance(X, tol) = tol * mean_var and
// terminates near the sklearn iteration count.
TEST(KMeansEndToEnd, TolScaledByVarianceMatchesSklearnConvergencePace) {
  constexpr std::size_t n = 5000;
  constexpr std::size_t d = 4;
  constexpr std::size_t k = 8;
  // Separation 50 vs sigma 0.5 produces variance-of-columns ~O(1e3), so the variance-scaled
  // threshold (tol * mean_var) is comfortably looser than the pre-fix (tol*tol) and iteration
  // counts collapse to a typical Lloyd pace of 2-20 steps.
  const Blobs b = makeBlobs(n, d, k, 0.5F, 77U);

  KMeans<float> km(k, 1);
  km.run(b.X, 300U, 1e-4F, 17U);
  EXPECT_TRUE(km.converged());
  EXPECT_LT(km.nIter(), 50U) << "nIter=" << km.nIter();
}

TEST(KMeansEndToEnd, ResetReleasesThenReruns) {
  constexpr std::size_t n = 200;
  constexpr std::size_t d = 4;
  constexpr std::size_t k = 3;
  const Blobs b = makeBlobs(n, d, k, 0.6F, 55U);

  KMeans<float> km(k, 1);
  km.run(b.X, 100, 1e-4F, 7U);
  EXPECT_GT(km.nIter(), 0U);
  km.reset();
  EXPECT_EQ(km.nIter(), 0U);
  EXPECT_FALSE(km.converged());
  km.run(b.X, 100, 1e-4F, 8U);
  EXPECT_GT(km.nIter(), 0U);
}

TEST(KMeansEndToEnd, LabelsMatchBruteForceArgminAtMidDim) {
  // d > pairwiseArgminMaxD routes the Lloyd assignment step through the internal chunked
  // materialized path. Shape is chosen so n exceeds one pairwiseArgminChunkRows boundary --
  // exercising both a whole chunk and a tail pass -- and so k is well inside the
  // [1, kNc<float>] envelope the single-call packB supports. The test pins label correctness
  // by comparing against scalar brute-force argmin over the final centroids, so any divergence
  // between the chunked driver and the textbook argmin_c ||x - c||^2 surfaces as a labels[i]
  // mismatch.
  constexpr std::size_t n = 600;
  constexpr std::size_t d = 96;
  constexpr std::size_t k = 16;
  const Blobs b = makeBlobs(n, d, k, 0.4F, 2027U);
  ASSERT_GT(d, clustering::math::defaults::pairwiseArgminMaxD);

  KMeans<float> km(k, 1);
  km.run(b.X, 100, 1e-4F, 42U);

  expectLabelsAndInertiaMatchBruteForce(b.X, km.centroids(), km.labels(), km.inertia());
}

// Exercises small dimension fits across serial and threaded pools. On targets without AVX2 these
// shapes route through the chunked materialized GEMM fallback.
TEST(KMeansEndToEnd, SmallDimMatchesBruteForceSerialAndThreaded) {
  constexpr std::size_t n = 400;
  constexpr std::size_t k = 5;
  clustering::math::OwnedPool pool(4);

  for (const std::size_t d : {std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
    const Blobs b = makeBlobs(n, d, k, 0.5F, static_cast<std::uint32_t>(500U + d));

    KMeans<float> kmSerial(k, 1);
    kmSerial.run(b.X, 100, 1e-4F, 42U);
    expectLabelsAndInertiaMatchBruteForce(b.X, kmSerial.centroids(), kmSerial.labels(),
                                          kmSerial.inertia());
    EXPECT_GT(purity(kmSerial.labels(), b.truth, k), 0.95) << "d=" << d;

    KMeans<float> kmThreaded(k, 4, pool);
    kmThreaded.run(b.X, 100, 1e-4F, 42U);
    expectLabelsAndInertiaMatchBruteForce(b.X, kmThreaded.centroids(), kmThreaded.labels(),
                                          kmThreaded.inertia());
    EXPECT_GT(purity(kmThreaded.labels(), b.truth, k), 0.95) << "d=" << d;
  }
}

// Exercises unaligned borrowed input at small d (both direct and fused AVX2 regimes) and reusing
// one fitter across aligned and unaligned inputs of identical shape. On AVX2 targets the unaligned
// borrow drops out of the SIMD path into the chunked GEMM fallback, so scratch buffers must be
// sized and resized for chunks.
TEST(KMeansEndToEnd, UnalignedBorrowAndAlignedReuseAtSmallDim) {
  constexpr std::size_t n = 400;
  constexpr std::size_t k = 5;
  clustering::math::OwnedPool pool(4);

  for (const std::size_t d : {std::size_t{4}, std::size_t{12}}) {
    const Blobs b = makeBlobs(n, d, k, 0.5F, static_cast<std::uint32_t>(300U + d));
    ASSERT_TRUE(b.X.isAligned<32>());

    NDArray<float, 1> storage({(n * d) + 1});
    std::copy_n(b.X.data(), n * d, storage.data() + 1);
    const float *unalignedPtr = storage.data() + 1;
    const auto unalignedX = NDArray<float, 2>::borrow(unalignedPtr, {n, d});
    ASSERT_FALSE(unalignedX.isAligned<32>());

    KMeans<float> kmUnaligned(k, 1);
    kmUnaligned.run(unalignedX, 100, 1e-4F, 42U);
    expectLabelsAndInertiaMatchBruteForce(unalignedX, kmUnaligned.centroids(), kmUnaligned.labels(),
                                          kmUnaligned.inertia());
    EXPECT_GT(purity(kmUnaligned.labels(), b.truth, k), 0.95) << "d=" << d;

    KMeans<float> kmReuse(k, 1);
    kmReuse.run(b.X, 100, 1e-4F, 42U);
    expectLabelsAndInertiaMatchBruteForce(b.X, kmReuse.centroids(), kmReuse.labels(),
                                          kmReuse.inertia());
    kmReuse.run(unalignedX, 100, 1e-4F, 42U);
    expectLabelsAndInertiaMatchBruteForce(unalignedX, kmReuse.centroids(), kmReuse.labels(),
                                          kmReuse.inertia());
    EXPECT_GT(purity(kmReuse.labels(), b.truth, k), 0.95) << "d=" << d;
    kmReuse.run(b.X, 100, 1e-4F, 42U);
    expectLabelsAndInertiaMatchBruteForce(b.X, kmReuse.centroids(), kmReuse.labels(),
                                          kmReuse.inertia());

    KMeans<float> kmThreadedReuse(k, 4, pool);
    kmThreadedReuse.run(b.X, 100, 1e-4F, 42U);
    kmThreadedReuse.run(unalignedX, 100, 1e-4F, 42U);
    expectLabelsAndInertiaMatchBruteForce(unalignedX, kmThreadedReuse.centroids(),
                                          kmThreadedReuse.labels(), kmThreadedReuse.inertia());
    EXPECT_GT(purity(kmThreadedReuse.labels(), b.truth, k), 0.95) << "d=" << d;
  }
}

// Exercises chunked assignment followed by Hamerly pruning on dense uniform random data where
// clusters share tight boundaries: unaligned X forces the chunked path at d=4, and d*k == 128
// activates Hamerly for iterations >= 1. Compares per-point squared distances with a relative
// tolerance because exact labels can differ on near ties.
TEST(KMeansEndToEnd, UnalignedUniformSmallDimChunkedThenHamerly) {
  constexpr std::size_t n = 1000;
  constexpr std::size_t d = 4;
  constexpr std::size_t k = 32;
  clustering::math::OwnedPool pool(4);

  NDArray<float, 1> storage({(n * d) + 1});
  std::mt19937 gen(2029U);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  for (std::size_t i = 0; i < n * d; ++i) {
    storage(i + 1) = dist(gen);
  }
  const float *unalignedPtr = storage.data() + 1;
  const auto unalignedX = NDArray<float, 2>::borrow(unalignedPtr, {n, d});
  ASSERT_FALSE(unalignedX.isAligned<32>());

  KMeans<float> kmSerial(k, 1);
  kmSerial.run(unalignedX, 50, 1e-4F, 42U);
  EXPECT_GT(kmSerial.nIter(), 1U);
  expectAssignedDistancesNearBest(unalignedX, kmSerial, k);

  KMeans<float> kmThreaded(k, 4, pool);
  kmThreaded.run(unalignedX, 50, 1e-4F, 42U);
  EXPECT_GT(kmThreaded.nIter(), 1U);
  expectAssignedDistancesNearBest(unalignedX, kmThreaded, k);
}

// Exercises the threaded Lloyd loop on the chunked tier at a small d. On AVX2 targets an unaligned
// X drops out of the direct and fused kernels. With more than one worker and n * d at or above
// the plex threshold (kMinPlexElems, 2^16 elements), the whole fit then runs inside the plex
// loop: one chunked GEMM pass, then Hamerly passes.
TEST(KMeansEndToEnd, UnalignedSmallDimThreadedAtPlexSize) {
  constexpr std::size_t k = 32;
  constexpr std::size_t plexMinElems = std::size_t{1} << 16;
  clustering::math::OwnedPool pool(4);

  // d = 4 belongs to the direct tier and needs d * k >= 128 for Hamerly; d = 16 belongs to the
  // fused tier. n is not a multiple of the 256-row chunk, so the last chunk is a partial one.
  for (const std::size_t d : {std::size_t{4}, std::size_t{16}}) {
    const std::size_t n = (plexMinElems / d) + 100;

    NDArray<float, 2> alignedX({n, d});
    NDArray<float, 1> storage({(n * d) + 1});
    std::mt19937 gen(static_cast<std::uint32_t>(2030U + d));
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    for (std::size_t i = 0; i < n * d; ++i) {
      const float v = dist(gen);
      alignedX.data()[i] = v;
      storage(i + 1) = v;
    }
    const float *unalignedPtr = storage.data() + 1;
    const auto unalignedX = NDArray<float, 2>::borrow(unalignedPtr, {n, d});
    ASSERT_TRUE(alignedX.isAligned<32>());
    ASSERT_FALSE(unalignedX.isAligned<32>());

    // One Lloyd pass from the same seed. The chunked GEMM pass must put the centroids where the
    // direct or fused kernel puts them for the aligned copy. Later passes repair a wrong first
    // assignment, so the fixed-point checks below cannot see one. The tolerance leaves room for
    // a near tie that the two kernels resolve differently.
    KMeans<float> onePassAligned(k, 4, pool);
    onePassAligned.run(alignedX, 1, 0.0F, 42U);
    KMeans<float> onePassUnaligned(k, 4, pool);
    onePassUnaligned.run(unalignedX, 1, 0.0F, 42U);
    expectAssignedDistancesNearBest(unalignedX, onePassUnaligned, k);
    for (std::size_t c = 0; c < k; ++c) {
      for (std::size_t t = 0; t < d; ++t) {
        EXPECT_NEAR(onePassUnaligned.centroids()(c, t), onePassAligned.centroids()(c, t), 0.05F)
            << "d=" << d << " c=" << c << " t=" << t;
      }
    }

    // tol = 0 runs every fit to an exact fixed point, so the centroids can be checked against
    // the cluster means. One fitter takes unaligned, aligned and unaligned input in turn, so the
    // chunk scratch is sized cold, dropped and sized again.
    KMeans<float> km(k, 4, pool);
    const std::array<const NDArray<float, 2> *, 3> inputs{&unalignedX, &alignedX, &unalignedX};
    for (const NDArray<float, 2> *X : inputs) {
      km.run(*X, 1000, 0.0F, 42U);
      ASSERT_TRUE(km.converged()) << "d=" << d;
      EXPECT_GT(km.nIter(), 1U) << "d=" << d;
      expectAssignedDistancesNearBest(*X, km, k);
      expectCentroidsAreClusterMeans(*X, km, k);
    }
  }
}

// Exercises LloydFusedGemm<float> with 32-byte-aligned X and a borrowed, unaligned centroid buffer
// at small d (both direct and fused AVX2 regimes). The predicates gate on both X and centroid
// alignment, so unaligned centroids must route through the chunked fallback without corrupting
// scratch, including when reusing one policy instance across aligned and unaligned centroids.
TEST(KMeansLloydFloat, UnalignedBorrowedCentroidsAtSmallDim) {
  constexpr std::size_t n = 400;
  constexpr std::size_t k = 5;
  clustering::math::OwnedPool pool(4);

  for (const std::size_t d : {std::size_t{4}, std::size_t{12}}) {
    const Blobs b = makeBlobs(n, d, k, 0.5F, static_cast<std::uint32_t>(800U + d));
    ASSERT_TRUE(b.X.isAligned<32>());

    const auto fillInitialCentroids = [d](NDArray<float, 2> &centroids) {
      for (std::size_t c = 0; c < k; ++c) {
        for (std::size_t t = 0; t < d; ++t) {
          centroids(c, t) = (t == 0) ? (static_cast<float>(c * 50) + 4.0F) : 1.0F;
        }
      }
    };

    clustering::kmeans::LloydFusedGemm<float> lloyd;
    NDArray<std::int32_t, 1> labels({n});

    // Warm on aligned centroids first, then switch the same policy to borrowed unaligned centroids.
    NDArray<float, 2> alignedCentroids({k, d});
    ASSERT_TRUE(alignedCentroids.isAligned<32>());
    fillInitialCentroids(alignedCentroids);
    double inertiaAligned = 0.0;
    std::size_t nIterAligned = 0;
    bool convergedAligned = false;
    lloyd.run(b.X, alignedCentroids, k, 100, 1e-4F, clustering::math::Pool{nullptr}, labels,
              inertiaAligned, nIterAligned, convergedAligned);
    EXPECT_TRUE(convergedAligned) << "d=" << d;

    NDArray<float, 1> serialStorage({(k * d) + 1});
    auto unalignedCentroidsSerial = NDArray<float, 2>::borrow(serialStorage.data() + 1, {k, d});
    ASSERT_FALSE(unalignedCentroidsSerial.isAligned<32>());
    fillInitialCentroids(unalignedCentroidsSerial);

    double inertiaSerial = 0.0;
    std::size_t nIterSerial = 0;
    bool convergedSerial = false;
    lloyd.run(b.X, unalignedCentroidsSerial, k, 100, 1e-4F, clustering::math::Pool{nullptr}, labels,
              inertiaSerial, nIterSerial, convergedSerial);
    EXPECT_TRUE(convergedSerial) << "d=" << d;
    EXPECT_GT(nIterSerial, 0U) << "d=" << d;
    expectLabelsAndInertiaMatchBruteForce(b.X, unalignedCentroidsSerial, labels, inertiaSerial);
    EXPECT_GT(purity(labels, b.truth, k), 0.95) << "d=" << d;

    NDArray<float, 1> threadedStorage({(k * d) + 1});
    auto unalignedCentroidsThreaded = NDArray<float, 2>::borrow(threadedStorage.data() + 1, {k, d});
    ASSERT_FALSE(unalignedCentroidsThreaded.isAligned<32>());
    fillInitialCentroids(unalignedCentroidsThreaded);

    double inertiaThreaded = 0.0;
    std::size_t nIterThreaded = 0;
    bool convergedThreaded = false;
    lloyd.run(b.X, unalignedCentroidsThreaded, k, 100, 1e-4F, clustering::math::Pool{&pool}, labels,
              inertiaThreaded, nIterThreaded, convergedThreaded);
    EXPECT_TRUE(convergedThreaded) << "d=" << d;
    EXPECT_GT(nIterThreaded, 0U) << "d=" << d;
    expectLabelsAndInertiaMatchBruteForce(b.X, unalignedCentroidsThreaded, labels, inertiaThreaded);
    EXPECT_GT(purity(labels, b.truth, k), 0.95) << "d=" << d;
  }
}

// Exercises LloydFusedGemm<double> at small d where float AVX2 builds dispatch to the direct or
// fused paths. Double always routes through the chunked GEMM fallback and must pack tiled B and
// allocate chunk scratch regardless of d.
TEST(KMeansLloydDouble, SmallDimConvergesAndMatchesBruteForce) {
  constexpr std::size_t n = 400;
  constexpr std::size_t k = 5;
  clustering::math::OwnedPool pool(4);

  for (const std::size_t d : {std::size_t{4}, std::size_t{12}}) {
    const Blobs b = makeBlobs(n, d, k, 0.5F, static_cast<std::uint32_t>(700U + d));
    NDArray<double, 2> X({n, d});
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t t = 0; t < d; ++t) {
        X(i, t) = static_cast<double>(b.X(i, t));
      }
    }

    const auto makeInitialCentroids = [d]() {
      NDArray<double, 2> centroids({k, d});
      for (std::size_t c = 0; c < k; ++c) {
        for (std::size_t t = 0; t < d; ++t) {
          centroids(c, t) = (t == 0) ? (static_cast<double>(c * 50) + 4.0) : 1.0;
        }
      }
      return centroids;
    };

    clustering::kmeans::LloydFusedGemm<double> lloyd;
    NDArray<std::int32_t, 1> labels({n});

    NDArray<double, 2> centroidsSerial = makeInitialCentroids();
    double inertiaSerial = 0.0;
    std::size_t nIterSerial = 0;
    bool convergedSerial = false;
    lloyd.run(X, centroidsSerial, k, 100, 1e-4, clustering::math::Pool{nullptr}, labels,
              inertiaSerial, nIterSerial, convergedSerial);
    EXPECT_TRUE(convergedSerial) << "d=" << d;
    EXPECT_GT(nIterSerial, 0U) << "d=" << d;
    expectLabelsAndInertiaMatchBruteForce(X, centroidsSerial, labels, inertiaSerial);
    EXPECT_GT(purity(labels, b.truth, k), 0.95) << "d=" << d;

    NDArray<double, 2> centroidsThreaded = makeInitialCentroids();
    double inertiaThreaded = 0.0;
    std::size_t nIterThreaded = 0;
    bool convergedThreaded = false;
    lloyd.run(X, centroidsThreaded, k, 100, 1e-4, clustering::math::Pool{&pool}, labels,
              inertiaThreaded, nIterThreaded, convergedThreaded);
    EXPECT_TRUE(convergedThreaded) << "d=" << d;
    EXPECT_GT(nIterThreaded, 0U) << "d=" << d;
    expectLabelsAndInertiaMatchBruteForce(X, centroidsThreaded, labels, inertiaThreaded);
    EXPECT_GT(purity(labels, b.truth, k), 0.95) << "d=" << d;
  }
}
