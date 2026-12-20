# Clustering {#mainpage}

<div class="hero">
  <div class="hero-tagline">
    Header-only C++20 clustering library &mdash; KD-Tree acceleration, AVX2 hot paths, a citor worker pool, and a nanobind Python binding.
  </div>
  <div class="hero-pills">
    <span class="hero-pill">C++20</span>
    <span class="hero-pill">AVX2 + FMA</span>
    <span class="hero-pill">Header-only</span>
    <span class="hero-pill">CPM / add_subdirectory</span>
    <span class="hero-pill">Python via nanobind</span>
  </div>
</div>

## Algorithms

- \ref clustering::DBSCAN "DBSCAN" &mdash; KD-tree-accelerated region queries; parallel via `citor`.
- \ref clustering::HDBSCAN "HDBSCAN*" &mdash; Campello 2015 hierarchy with Prim / Boruvka / NN-Descent MST backends, EOM + leaf extraction, GLOSH outlier scores.
- \ref clustering::KMeans "k-means" &mdash; fused argmin-GEMM Lloyd with greedy k-means++ and AFK-MC2 seeders; direct small-d kernel; chunked materialized fallback.
- \ref clustering::NDArray "NDArray" &mdash; shape/stride owned-or-borrowed tensor, layout-tagged for contiguity, with aligned-allocator storage.

## Install (CMake via CPM, recommended)

```cmake
include(CPM.cmake)

CPMAddPackage(
    NAME clustering
    GITHUB_REPOSITORY Lallapallooza/clustering
    GIT_TAG v0.14.0
    OPTIONS "CLUSTERING_USE_AVX2 ON"
)

target_link_libraries(MyTarget PRIVATE clustering::clustering)
```

Consumers get the `clustering::clustering` INTERFACE target with `-mavx2 -mfma` (`/arch:AVX2` with MSVC) and the `CLUSTERING_USE_AVX2` compile definition. Tests, benchmarks, the demo, install rules, and clang-tidy default to **OFF** when pulled in as a dependency.

### Install (add_subdirectory)

```bash
git clone https://github.com/Lallapallooza/clustering.git third_party/clustering
```

```cmake
add_subdirectory(third_party/clustering)
target_link_libraries(MyTarget PRIVATE clustering::clustering)
```

### Install (Conan 2.x)

clustering depends on citor. ConanCenter has no citor package, so build both packages from their recipes. Run these commands in a clustering checkout:

```bash
git clone --branch v0.6.7 https://github.com/Lallapallooza/citor.git
conan create citor/packaging/conan
conan create packaging/conan -s compiler.cppstd=20
conan install --requires=clustering/0.14.0 -s compiler.cppstd=20
```

The `with_avx2` option is `True` by default. On x86 it adds the AVX2 compiler flags and the `CLUSTERING_USE_AVX2` define to your targets.

### Install (vcpkg overlay port)

The overlay port builds the clustering checkout that contains it. Check out the tag that you want, then run these commands in the checkout:

```bash
git clone --branch v0.6.7 https://github.com/Lallapallooza/citor.git
vcpkg install clustering \
  --overlay-ports=packaging/vcpkg/ports \
  --overlay-ports=citor/packaging/vcpkg/ports
```

### Install (cmake --install)

```bash
cmake -S . -B build -DCLUSTERING_BUILD_TESTS=OFF -DCLUSTERING_BUILD_BENCHMARK=OFF -DCLUSTERING_BUILD_DEMO=OFF
cmake --install build --prefix /opt/clustering
```

The install step also installs citor into the same prefix. Add the prefix to `CMAKE_PREFIX_PATH`, then use:

```cmake
find_package(clustering 0.14.0 REQUIRED)
target_link_libraries(MyTarget PRIVATE clustering::clustering)
```

## Install (Python, from PyPI)

```bash
pip install clustering-cpp
```

The PyPI project is named `clustering-cpp`. The module you import is `clustering`.

Wheels are published for CPython 3.10 and later on Linux (x86-64 and aarch64) and Windows (x86-64). The x86-64 wheels need a CPU with AVX2 and FMA. The aarch64 wheels run the portable code, without the AVX2 kernels. On other platforms pip builds from source, which is not tested.

## Install (Python, via uv from GitHub)

The Python binding is built through scikit-build-core + nanobind. Install straight from a release tag with `uv`:

```bash
uv pip install "clustering-cpp @ git+https://github.com/Lallapallooza/clustering.git@v0.14.0"
```

Or from `main`:

```bash
uv pip install "clustering-cpp @ git+https://github.com/Lallapallooza/clustering.git"
```

The build needs a C++20 toolchain (`clang++-18` or `g++-13`), CMake >= 3.22, and Ninja; everything else is wheeled.

### Install (Python, editable from a clone)

```bash
git clone https://github.com/Lallapallooza/clustering.git
cd clustering
uv sync --group dev
uv pip install -e .
```

`uv pip install -e .` triggers the scikit-build-core build; subsequent `uv run` invocations reuse the compiled extension, which is importable as `clustering`.

## C++ usage

### DBSCAN

```cpp
#include "clustering/dbscan.h"

int main() {
  clustering::NDArray<float, 2> points({numPoints, dimensions});
  // ... fill points ...

  clustering::DBSCAN<float> dbscan(/*eps=*/0.5f, /*minPts=*/5, /*nJobs=*/4);
  dbscan.run(points);

  std::cout << "labels:     " << dbscan.labels().dim(0) << '\n';
  std::cout << "n_clusters: " << dbscan.nClusters() << '\n';
}
```

A query model whose constructor needs runtime configuration goes through the factory overload of
`run`. Here `MyToroidalIndex` stands for your own index type, and `periods` for its configuration:

```cpp
clustering::DBSCAN<float, MyToroidalIndex> dbscan(/*eps=*/1.5f, /*minPts=*/3);
dbscan.run(points, [&](const clustering::NDArray<float, 2> &X, clustering::math::Pool pool) {
  return MyToroidalIndex(X, periods, pool);
});
```

The factory runs once for each non-empty fit and must return the `DBSCAN` query-model type.

### HDBSCAN

```cpp
#include "clustering/hdbscan.h"

clustering::NDArray<float, 2> X({n, d});
// ... fill X ...

clustering::HDBSCAN<float> hdb(/*minClusterSize=*/5);
hdb.run(X);

const auto& labels   = hdb.labels();          // length n; -1 is noise
const auto& outliers = hdb.outlierScores();   // length n; GLOSH in [0, 1]
std::cout << "n_clusters: " << hdb.nClusters() << '\n';
```

### k-means

```cpp
#include "clustering/kmeans.h"

clustering::NDArray<float, 2> X({n, d});
// ... fill X ...

clustering::KMeans<float> km(/*k=*/16, /*nJobs=*/4);
km.run(X, /*maxIter=*/300, /*tol=*/1e-4f, /*seed=*/42);

const auto& labels    = km.labels();     // length n; entries in [0, k)
const auto& centroids = km.centroids();  // k x d
std::cout << "inertia: " << km.inertia() << '\n';
```

## Python usage

```python
import numpy as np
from clustering import dbscan, kmeans, hdbscan

X = np.random.rand(10_000, 4).astype(np.float32)

# DBSCAN
dbscan_labels = dbscan(X, eps=0.5, min_pts=5, n_jobs=4)

# HDBSCAN
hdb_labels, outlier_scores, n_clusters = hdbscan(X, min_cluster_size=5)

# k-means
km_labels, centroids, inertia, n_iter, converged = kmeans(X, k=16, n_jobs=4)
```

## Testing

### C++ test suite

```bash
cmake -S . -B build -G Ninja
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Run a single target or a single GTest case:

```bash
ctest --test-dir build --output-on-failure -R kmeans_lloyd_test
./build/tests/kmeans_lloyd_test --gtest_filter='KMeansLloyd.SmallD*'
```

### Python test suite

```bash
uv run pytest                  # exercises pybench internals + binding smoke tests
```

### Benchmarks (head-to-head vs scikit-learn)

```bash
uv run python -m pybench --list                             # list recipes
uv run python -m pybench --algo kmeans --sizes 5000 50000   # narrow run
uv run python -m pybench                                    # full matrix
```

The benchmark harness is not part of the published package. Run it from a clone, after `uv sync`.

Start narrow (`--algo`, `--sizes`) when iterating; the full matrix takes minutes to tens of minutes. `--ours-only` skips the sklearn baseline for tight CPU-perf loops.

## Build options

All default **ON** when this is the top-level project and **OFF** when consumed as a subdirectory.

| Option | Default | Effect |
|---|---|---|
| `CLUSTERING_BUILD_BENCHMARK` | ON (top-level) | Google Benchmark targets (`kdtree_benchmark`, `gemm_benchmark`, `kmeans_benchmark`, `dbscan_benchmark`, `nn_descent_benchmark`). |
| `CLUSTERING_BUILD_TESTS` | ON (top-level) | GoogleTest target and the `tests/` subtree. |
| `CLUSTERING_ENABLE_CLANG_TIDY` | ON (top-level) | Per-target clang-tidy wiring. Not a pre-commit hook. |
| `CLUSTERING_USE_AVX2` | auto-detected | `-mavx2 -mfma` (`/arch:AVX2` with MSVC) + `CLUSTERING_USE_AVX2` define on the interface target. |
| `CLUSTERING_BUILD_WITH_SANITIZER` | OFF | Adds `-fsanitize=thread -fno-omit-frame-pointer`. |
| `CLUSTERING_BUILD_DOCS` | OFF | Builds this API documentation site via Doxygen. |

## Pre-commit hooks

```bash
uv sync --group dev
uv run pre-commit install                        # pre-commit hook (once)
uv run pre-commit install --hook-type commit-msg # commit-msg hook (once)
uv run pre-commit run --all-files                # run every hook on the repo
```

`clang-format`, `gersemi`, `ruff`, whitespace/YAML checks, and Conventional-Commits enforcement via commitizen. `clang-tidy` is **not** a pre-commit hook &mdash; it runs inside the build when `CLUSTERING_ENABLE_CLANG_TIDY=ON` and in CI.

## Source

Code lives at [github.com/Lallapallooza/clustering](https://github.com/Lallapallooza/clustering). CI mirrors the local loop (clang-18 + Ninja + ctest).
