#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "clustering/math/thread.h"
#include "clustering/ndarray.h"

namespace clustering::index {

/**
 * @brief Radius-neighborhood adjacency with per-point core flags.
 *
 * `rows[i]` lists neighbours of point @c i within the query radius, always including @c i
 * itself and every neighbour @c j with `j > i`. Rows of core points may omit neighbours with
 * `j < i`: their degree already carries the core verdict, and the component build reads only
 * the `j > i` half. Rows of non-core points are complete in both directions so border
 * assignment can scan every adjacent core.
 *
 * `isCore[i]` is nonzero iff point @c i has at least @c minPts neighbours within the radius,
 * counting itself, measured on the full two-sided degree regardless of what @c rows stores.
 *
 * Together, @c rows and @c extraEdges cover the core-core connectivity of the eps-graph:
 * every pair of density-reachable cores is joined by a chain of edges present in one or the
 * other.
 */
struct CoreAdjacency {
  std::vector<std::vector<std::int32_t>> rows; ///< Per-point neighbour lists.
  std::vector<std::uint8_t> isCore;            ///< Per-point core flag from the full degree.
  /// Core-core edges carried outside @c rows. A backend that proves a whole leaf lies inside
  /// a core point's ball may link the point to one leaf representative here instead of
  /// materializing every member in the row; both endpoints are cores and the edge is a real
  /// eps-neighbour pair, so component building treats these exactly like row edges.
  std::vector<std::pair<std::int32_t, std::int32_t>> extraEdges;
};

/**
 * @brief Contract for spatial indexes that can surface the radius-neighborhood adjacency
 *        over a borrowed point cloud in one call.
 *
 * DBSCAN reduces core-point detection and cluster expansion to neighbor lookups on the radius
 * graph; any satisfying backend is free to build that graph however its geometry favours
 * (tree walk for low dim, blocked pairwise for high dim). Carrying the core threshold into
 * the query lets a backend skip materializing edge halves no consumer reads.
 *
 * The concept places no requirement on construction. @c DBSCAN builds the index itself when the
 * index is constructible from the point cloud, or from the point cloud and a worker pool.
 * An index with any other constructor is built by the caller through the factory overload of
 * the DBSCAN fit.
 *
 * @tparam Q Candidate index type.
 * @tparam T Element type of the point cloud.
 */
template <class Q, class T>
concept RangeIndex = requires(const Q &q, T radius, std::size_t minPts, math::Pool pool) {
  { q.query(radius, minPts, pool) } -> std::same_as<CoreAdjacency>;
};

} // namespace clustering::index
