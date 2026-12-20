# C++ Clustering Library

[![CI](https://github.com/Lallapallooza/clustering/actions/workflows/ci.yml/badge.svg)](https://github.com/Lallapallooza/clustering/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Lallapallooza/clustering)](https://github.com/Lallapallooza/clustering/releases/latest)

Header-only C++20 clustering library with KD-Tree acceleration, AVX2
hot paths, and a thread pool for parallel workloads. Ships DBSCAN,
HDBSCAN*, and k-means with a nanobind Python binding.

API docs: [Lallapallooza.github.io/clustering](https://Lallapallooza.github.io/clustering/).

## Features
- Header-only C++20, no runtime deps.
- Any point dimension; AVX2 fast path at >= 8 dims.
- **DBSCAN** -- KD-Tree-accelerated region queries, parallel via thread pool.
- **HDBSCAN\*** -- Campello 2015 hierarchy with Prim / Boruvka / NN-Descent MST backends, EOM + leaf extraction, GLOSH outlier scores.
- **k-means** -- fused argmin-GEMM Lloyd with greedy k-means++ and AFK-MC2 seeders, direct small-d kernel, chunked materialized fallback.
- Python binding via nanobind (zero-copy output).

## Installation
**C++ 20 compiler is required.** CI builds and tests the library with GCC 14 (x86-64 and aarch64), Clang 19 and MSVC 2022 (x64).

### C++ via CPM (recommended)

```cmake
CPMAddPackage(
    NAME clustering
    GITHUB_REPOSITORY Lallapallooza/clustering
    GIT_TAG v0.14.0
    OPTIONS "CLUSTERING_USE_AVX2 ON"
)
target_link_libraries(MyTargetName PRIVATE clustering::clustering)
```

### C++ via add_subdirectory

```bash
git clone git@github.com:Lallapallooza/clustering.git
```

```cmake
add_subdirectory(clustering)
target_link_libraries(MyTargetName PRIVATE clustering::clustering)
```

### C++ via Conan 2.x

clustering depends on citor. ConanCenter has no citor package, so build both packages from their recipes. Run these commands in a clustering checkout:

```bash
git clone --branch v0.6.7 https://github.com/Lallapallooza/citor.git
conan create citor/packaging/conan
conan create packaging/conan -s compiler.cppstd=20
conan install --requires=clustering/0.14.0 -s compiler.cppstd=20
```

```cmake
find_package(clustering REQUIRED)
target_link_libraries(MyTargetName PRIVATE clustering::clustering)
```

The `with_avx2` option is `True` by default. On x86 it adds the AVX2 compiler flags and the `CLUSTERING_USE_AVX2` define to your targets.

### C++ via vcpkg (overlay port)

The overlay port builds the clustering checkout that contains it. Check out the tag that you want, then run these commands in the checkout:

```bash
git clone --branch v0.6.7 https://github.com/Lallapallooza/citor.git
vcpkg install clustering \
  --overlay-ports=packaging/vcpkg/ports \
  --overlay-ports=citor/packaging/vcpkg/ports
```

### C++ via `cmake --install`

```bash
cmake -S . -B build -DCLUSTERING_BUILD_TESTS=OFF -DCLUSTERING_BUILD_BENCHMARK=OFF -DCLUSTERING_BUILD_DEMO=OFF
cmake --install build --prefix /opt/clustering
```

The install step also installs citor into the same prefix. Add the prefix to `CMAKE_PREFIX_PATH`, then use:

```cmake
find_package(clustering 0.14.0 REQUIRED)
target_link_libraries(MyTargetName PRIVATE clustering::clustering)
```

### Python from PyPI

```bash
pip install clustering-cpp
```

The PyPI project is named `clustering-cpp`. The module you import is `clustering`.

Wheels are published for CPython 3.10 and later on Linux (x86-64 and aarch64) and Windows (x86-64). The x86-64 wheels need a CPU with AVX2 and FMA. The aarch64 wheels run the portable code, without the AVX2 kernels. On other platforms pip builds from source, which is not tested.

### Python via `uv` from GitHub

Install a specific tag:

```bash
uv pip install "clustering-cpp @ git+https://github.com/Lallapallooza/clustering.git@v0.14.0"
```

Or the latest `main`:

```bash
uv pip install "clustering-cpp @ git+https://github.com/Lallapallooza/clustering.git"
```

The build uses scikit-build-core + nanobind and needs a C++20 toolchain plus CMake >= 3.22 and Ninja.

## Examples

### DBSCAN

```cpp
#include "clustering/dbscan.h"

int main() {
  NDArray<float, 2> points({numPoints, dimensions});
  fillPoints(points); // Fill points with data

  DBSCAN<float> dbscan(eps, minPts, n_jobs);
  dbscan.run(points);

  std::cout << "Labels size: " << dbscan.labels().size() << std::endl;
  std::cout << "Number of clusters: " << dbscan.nClusters() << std::endl;
}
```

### k-means

```cpp
#include "clustering/kmeans.h"

int main() {
  NDArray<float, 2> X({n, d});
  fillData(X);

  clustering::KMeans<float> km(k, nJobs);
  km.run(X, /*maxIter=*/300, /*tol=*/1e-4f, /*seed=*/42);

  const auto &labels = km.labels();       // NDArray<int32_t, 1>
  const auto &centroids = km.centroids(); // NDArray<float, 2>
  std::cout << "Inertia: " << km.inertia() << std::endl;
  std::cout << "Iterations: " << km.nIter() << std::endl;
}
```

### Python

```python
import numpy as np
from clustering import dbscan, kmeans

X = np.random.rand(10000, 4).astype(np.float32)

# DBSCAN
labels = dbscan(X, eps=0.5, min_pts=5, n_jobs=4)

# k-means
labels, centroids, inertia, n_iter, converged = kmeans(X, k=16, n_jobs=4)
```

## Performance

Benchmark against scikit-learn:

```bash
uv sync                                                      # builds the extension, installs the benchmark dependencies
uv run python -m pybench                                     # full suite
uv run python -m pybench --algo dbscan --sizes 1000 10000    # quick run
uv run python -m pybench --algo kmeans --sizes 5000 50000    # quick run
uv run python -m pybench --list                              # show available recipes
uv run python -m pybench vis --results benchmark_results/results.json \
    --out benchmark_results/                                 # cluster panels per dim
```

The benchmark harness is not part of the published package. Run it from a clone of this repository.

`bench` writes a `.labels.npz` sidecar next to each PNG; `vis` reads it and renders ground-truth / ours / theirs / disagreement panels for the low / mid / high dims of the partition (or `--all-dims`). Pass `--no-labels` to skip.

k-means vs scikit-learn (n_clusters=16, varying n and n_jobs)
![kmeans](https://raw.githubusercontent.com/Lallapallooza/clustering/main/resources/kmeans_benchmark.png)

## Development

Local build:

```bash
cmake -S . -B build
cmake --build build -j
./build/clustering_demo
./build/kdtree_benchmark
```

Run tests:

```bash
ctest --test-dir build --output-on-failure
```

Useful flags (all default ON when this is the top-level project, OFF when consumed as a subdirectory):

- `-DCLUSTERING_BUILD_BENCHMARK=OFF` skip the Google Benchmark target.
- `-DCLUSTERING_BUILD_TESTS=OFF` skip the GoogleTest target.
- `-DCLUSTERING_ENABLE_CLANG_TIDY=OFF` skip clang-tidy.
- `-DCLUSTERING_USE_AVX2=OFF` disable AVX2 (auto-detected by default).
- `-DCLUSTERING_BUILD_WITH_SANITIZER=ON` build with ThreadSanitizer.

### Pre-commit

Formatting and linting hooks run via [pre-commit](https://pre-commit.com/). pre-commit builds an isolated environment for each hook, so it does not need the Python extension built; install it as a standalone tool:

```bash
uv tool install pre-commit
pre-commit install                        # pre-commit hook (once)
pre-commit install --hook-type commit-msg # commit-msg hook (once)
pre-commit run --all-files                # run every hook on the repo
```

The `doxygen-build` hook also needs `doxygen`, `dot` (Graphviz), `cmake` and `ninja` on `PATH`. `uv sync --group dev` builds the `_clustering` extension, which needs the Python development headers (`python3-dev` on Debian and Ubuntu).

After `install`, hooks run automatically on `git commit`. The configured hooks are `clang-format` for C++, `gersemi` for CMake, `ruff` for Python, the standard whitespace/YAML checks, and `commitizen` which enforces [Conventional Commits](https://www.conventionalcommits.org/) on the commit message itself (e.g. `feat:`, `fix:`, `build:`, `chore:`, `docs:`).

clang-tidy is **not** a pre-commit hook (too slow, needs a compile database). It runs as part of the build whenever `CLUSTERING_ENABLE_CLANG_TIDY` is on, and in CI.

## TODO
- [x] DBSCAN
- [x] KMeans
- [ ] HDBSCAN
- [ ] EM
- [ ] Spectral Clustering
