#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>

#include "clustering/dbscan.h"
#include "clustering/index/auto_range_index.h"
#include "clustering/index/brute_force_pairwise.h"
#include "clustering/index/kdtree.h"
#include "clustering/index/range_query.h"

using clustering::BruteForcePairwise;
using clustering::DBSCAN;
using clustering::KDTree;
using clustering::KDTreeDistanceType;
using clustering::NDArray;
using clustering::index::AutoRangeIndex;

namespace {
struct MissingQueryIndex {
  explicit MissingQueryIndex(const NDArray<float, 2> & /*points*/) {}
};

class ConfiguredBruteForceIndex {
public:
  explicit ConfiguredBruteForceIndex(const NDArray<float, 2> &points,
                                     const std::array<float, 2> periods,
                                     const clustering::math::Pool /*pool*/,
                                     std::array<float, 2> *observedPeriods)
      : m_index(points), m_periods(periods), m_observedPeriods(observedPeriods) {}

  clustering::index::CoreAdjacency query(float radius, std::size_t minPts,
                                         clustering::math::Pool pool) const {
    if (m_observedPeriods != nullptr) {
      *m_observedPeriods = m_periods;
    }
    return m_index.query(radius, minPts, pool);
  }

private:
  BruteForcePairwise<float> m_index;
  std::array<float, 2> m_periods{0.0F, 0.0F};
  std::array<float, 2> *m_observedPeriods{nullptr};
};

// True when DBSCAN can fit with this model and no factory.
template <class Model>
concept RunsWithoutFactory =
    requires(DBSCAN<float, Model> &dbscan, const NDArray<float, 2> &points) { dbscan.run(points); };

// True when the factory overload accepts this callable for this model.
template <class Model, class Factory>
concept RunsWithFactory = requires(DBSCAN<float, Model> &dbscan, const NDArray<float, 2> &points,
                                   Factory &factory) { dbscan.run(points, factory); };

using ConfiguredIndexFactory = ConfiguredBruteForceIndex (*)(const NDArray<float, 2> &,
                                                             clustering::math::Pool);
using BruteForceIndexFactory = BruteForcePairwise<float> (*)(const NDArray<float, 2> &,
                                                             clustering::math::Pool);
} // namespace

static_assert(!clustering::index::RangeIndex<MissingQueryIndex, float>);
static_assert(clustering::index::RangeIndex<ConfiguredBruteForceIndex, float>);
// A model that DBSCAN can build from the points, with or without a pool, fits without a factory.
static_assert(RunsWithoutFactory<BruteForcePairwise<float>>);
static_assert(RunsWithoutFactory<AutoRangeIndex<float>>);
// A model that needs runtime configuration has no such overload and must use a factory.
static_assert(!RunsWithoutFactory<ConfiguredBruteForceIndex>);
static_assert(RunsWithFactory<ConfiguredBruteForceIndex, ConfiguredIndexFactory>);
// A factory that returns another model type is rejected at the call site.
static_assert(!RunsWithFactory<ConfiguredBruteForceIndex, BruteForceIndexFactory>);
static_assert(clustering::index::RangeIndex<KDTree<float, KDTreeDistanceType::kEucledian>, float>);
static_assert(clustering::index::RangeIndex<BruteForcePairwise<float>, float>);
static_assert(clustering::index::RangeIndex<AutoRangeIndex<float>, float>);

namespace {

// Three well-separated unit-variance blobs at centres +/- 10. Any eps well below 10 resolves
// three clusters regardless of dim.
NDArray<float, 2> makeThreeBlobs(std::size_t perBlob, std::size_t d, std::uint64_t seed) {
  NDArray<float, 2> points({perBlob * 3, d});
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> jitter(0.0f, 0.05f);
  const std::array<float, 3> centers{-10.0f, 0.0f, 10.0f};
  for (std::size_t b = 0; b < 3; ++b) {
    for (std::size_t i = 0; i < perBlob; ++i) {
      for (std::size_t k = 0; k < d; ++k) {
        points[(b * perBlob) + i][k] = centers[b] + jitter(rng);
      }
    }
  }
  return points;
}

} // namespace

TEST(DBSCAN, FindsTwoWellSeparatedClusters) {
  NDArray<float, 2> points({10, 2});
  for (std::size_t i = 0; i < 5; ++i) {
    points[i][0] = static_cast<float>(i) * 0.1f;
    points[i][1] = 0.0f;
  }
  for (std::size_t i = 5; i < 10; ++i) {
    points[i][0] = 10.0f + (static_cast<float>(i - 5) * 0.1f);
    points[i][1] = 0.0f;
  }

  DBSCAN<float> dbscan(0.3f, 2, 1);
  dbscan.run(points);

  EXPECT_EQ(dbscan.nClusters(), 2u);
  EXPECT_NE(dbscan.labels().flatIndex(0), dbscan.labels().flatIndex(5));
}

TEST(DBSCAN, SupportsRuntimeConfiguredQueryModelFactory) {
  NDArray<float, 2> points({10, 2});
  for (std::size_t i = 0; i < 5; ++i) {
    points[i][0] = static_cast<float>(i) * 0.1f;
    points[i][1] = 0.0f;
  }
  for (std::size_t i = 5; i < 10; ++i) {
    points[i][0] = 10.0f + (static_cast<float>(i - 5) * 0.1f);
    points[i][1] = 0.0f;
  }

  const std::array<float, 2> firstPeriods{12.0F, 20.0F};
  const std::array<float, 2> secondPeriods{30.0F, 40.0F};
  std::array<float, 2> observedPeriods{0.0F, 0.0F};
  std::size_t factoryCalls = 0;
  DBSCAN<float, ConfiguredBruteForceIndex> dbscan(0.3f, 2, 1);

  dbscan.run(points, [&](const NDArray<float, 2> &input, clustering::math::Pool pool) {
    ++factoryCalls;
    // The factory receives the caller's array, not a copy, so the model may borrow it.
    EXPECT_EQ(&input, &points);
    return ConfiguredBruteForceIndex(input, firstPeriods, pool, &observedPeriods);
  });

  EXPECT_EQ(dbscan.nClusters(), 2u);
  EXPECT_EQ(observedPeriods, firstPeriods);
  EXPECT_EQ(factoryCalls, 1u);

  dbscan.run(points, [&](const NDArray<float, 2> &input, clustering::math::Pool pool) {
    ++factoryCalls;
    return ConfiguredBruteForceIndex(input, secondPeriods, pool, &observedPeriods);
  });

  EXPECT_EQ(dbscan.nClusters(), 2u);
  EXPECT_EQ(observedPeriods, secondPeriods);
  EXPECT_EQ(factoryCalls, 2u);
}

TEST(DBSCAN, DoesNotInvokeQueryModelFactoryForEmptyInput) {
  const NDArray<float, 2> points({0, 2});
  std::size_t factoryCalls = 0;
  DBSCAN<float, ConfiguredBruteForceIndex> dbscan(0.3f, 2, 1);

  dbscan.run(points, [&](const NDArray<float, 2> &input, clustering::math::Pool pool) {
    ++factoryCalls;
    return ConfiguredBruteForceIndex(input, {12.0F, 20.0F}, pool, nullptr);
  });

  EXPECT_EQ(factoryCalls, 0u);
  EXPECT_EQ(dbscan.nClusters(), 0u);
  EXPECT_EQ(dbscan.labels().dim(0), 0u);
}

TEST(DBSCAN, MarksIsolatedPointsAsNoise) {
  NDArray<float, 2> points({6, 2});
  for (std::size_t i = 0; i < 5; ++i) {
    points[i][0] = static_cast<float>(i) * 0.1f;
    points[i][1] = 0.0f;
  }
  points[5][0] = 1000.0f;
  points[5][1] = 1000.0f;

  DBSCAN<float> dbscan(0.3f, 2, 1);
  dbscan.run(points);

  EXPECT_EQ(dbscan.nClusters(), 1u);
  EXPECT_EQ(dbscan.labels().flatIndex(5), DBSCAN<float>::NOISY);
}

TEST(DBSCAN, SmallLowDimHighThreadCountMatchesSerial) {
  const auto points = makeThreeBlobs(64, 2, /*seed=*/0xDB5CA);

  DBSCAN<float> serial(1.0f, 5, 1);
  serial.run(points);

  DBSCAN<float> parallel(1.0f, 5, 16);
  parallel.run(points);

  ASSERT_EQ(parallel.nClusters(), serial.nClusters());
  for (std::size_t i = 0; i < points.dim(0); ++i) {
    EXPECT_EQ(parallel.labels().flatIndex(i), serial.labels().flatIndex(i)) << "i=" << i;
  }
}

// A border point reachable from two separate clusters must land in the lower of the two cluster
// ids; the tie-break is deterministic so both adjacency producers agree on the partition, which
// keeps the result ARI-stable.
TEST(DBSCAN, BorderPointTakesLowestAdjacentClusterId) {
  // Cluster 0 cores at x in {-0.6,-0.4,-0.2,0.0}, cluster 1 cores at {1.8,2.0,2.2,2.4}, both dense
  // enough that every member has degree 4 at eps=1.0. The border at x=0.9 sits within eps of one
  // core in each cluster (x=0.0 and x=1.8) but only reaches three points total, so it is non-core.
  // The two clusters' nearest cores are 1.8 apart, beyond eps, so they never merge.
  NDArray<float, 2> points({9, 2});
  const std::array<float, 9> xs{-0.6f, -0.4f, -0.2f, 0.0f, 1.8f, 2.0f, 2.2f, 2.4f, 0.9f};
  for (std::size_t i = 0; i < xs.size(); ++i) {
    points[i][0] = xs[i];
    points[i][1] = 0.0f;
  }

  {
    DBSCAN<float, KDTree<float, KDTreeDistanceType::kEucledian>> viaTree(1.0f, 4, 1);
    viaTree.run(points);
    ASSERT_EQ(viaTree.nClusters(), 2u);
    const auto cluster0 = viaTree.labels().flatIndex(0);
    const auto cluster1 = viaTree.labels().flatIndex(4);
    EXPECT_EQ(cluster0, 0);
    EXPECT_EQ(cluster1, 1);
    for (std::size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(viaTree.labels().flatIndex(i), cluster0);
      EXPECT_EQ(viaTree.labels().flatIndex(i + 4), cluster1);
    }
    EXPECT_EQ(viaTree.labels().flatIndex(8), cluster0) << "border must take the lower cluster id";
  }
  {
    DBSCAN<float, BruteForcePairwise<float>> viaBrute(1.0f, 4, 1);
    viaBrute.run(points);
    ASSERT_EQ(viaBrute.nClusters(), 2u);
    EXPECT_EQ(viaBrute.labels().flatIndex(8), viaBrute.labels().flatIndex(0))
        << "brute-force border must take the lower cluster id too";
  }
}

// Both backends must produce the same partition across the KDTree/brute-force dimension
// boundary so callers who pin either explicitly see identical clustering behaviour.
TEST(DBSCAN, ExplicitBackendsAgreeAcrossDims) {
  for (const std::size_t d : {4U, 8U, 16U, 32U, 64U}) {
    const auto points = makeThreeBlobs(200, d, /*seed=*/0xC10D + d);

    DBSCAN<float, KDTree<float, KDTreeDistanceType::kEucledian>> viaTree(1.0f, 5, 2);
    viaTree.run(points);

    DBSCAN<float, BruteForcePairwise<float>> viaBrute(1.0f, 5, 2);
    viaBrute.run(points);

    ASSERT_EQ(viaTree.nClusters(), 3u) << "fixture degenerate at d=" << d;
    ASSERT_EQ(viaBrute.nClusters(), viaTree.nClusters()) << "backend mismatch at d=" << d;
    for (std::size_t i = 0; i < points.dim(0); ++i) {
      EXPECT_EQ(viaTree.labels().flatIndex(i), viaBrute.labels().flatIndex(i))
          << "label mismatch at d=" << d << " i=" << i;
    }
  }
}
