"""DBSCAN, HDBSCAN and k-means for NumPy arrays, backed by a C++20 library."""

from importlib.metadata import PackageNotFoundError, version

from ._build_config import AVX2 as _BUILT_WITH_AVX2


def _cpu_flags() -> set[str] | None:
    """Return the CPU feature flags on Linux, or None when they cannot be read."""
    try:
        with open("/proc/cpuinfo", encoding="ascii", errors="ignore") as cpuinfo:
            for line in cpuinfo:
                if line.startswith("flags"):
                    return set(line.partition(":")[2].split())
    except OSError:
        return None
    return None


# An extension compiled with AVX2 stops the interpreter with an illegal
# instruction on a CPU that lacks it. Raise an ImportError before loading it.
if _BUILT_WITH_AVX2:
    _flags = _cpu_flags()
    if _flags is not None and not {"avx2", "fma"} <= _flags:
        raise ImportError("this build of clustering needs a CPU with AVX2 and FMA")

from ._clustering import dbscan, hdbscan, kmeans  # noqa: E402

try:
    __version__ = version("clustering-cpp")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["__version__", "dbscan", "hdbscan", "kmeans"]
