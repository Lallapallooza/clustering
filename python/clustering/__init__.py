"""DBSCAN, HDBSCAN and k-means for NumPy arrays, backed by a C++20 library."""

import sys
from importlib.metadata import PackageNotFoundError, version

from ._build_config import AVX2 as _BUILT_WITH_AVX2


def _linux_lacks_avx2() -> bool:
    """Return True when /proc/cpuinfo lists the CPU flags and AVX2 or FMA is not among them."""
    try:
        with open("/proc/cpuinfo", encoding="ascii", errors="ignore") as cpuinfo:
            for line in cpuinfo:
                if line.startswith("flags"):
                    return not {"avx2", "fma"} <= set(line.partition(":")[2].split())
    except OSError:
        return False
    return False


def _windows_lacks_avx2() -> bool:
    """Return True only when Windows reports for certain that AVX2 is missing."""
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32")
    # Bit 2 of the enabled extended-state mask is AVX. Without AVX there is no AVX2.
    kernel32.GetEnabledXStateFeatures.restype = ctypes.c_uint64
    if not kernel32.GetEnabledXStateFeatures() & 0x4:
        return True
    # 39 is PF_AVX_INSTRUCTIONS_AVAILABLE and 40 is PF_AVX2_INSTRUCTIONS_AVAILABLE. A Windows
    # version that predates these two flags answers 0 for both, so a 0 for AVX2 counts only
    # when the same call reports AVX.
    present = kernel32.IsProcessorFeaturePresent
    return bool(present(39)) and not present(40)


def _cpu_lacks_avx2() -> bool:
    """Return True when the CPU is known to lack AVX2. Unknown counts as False."""
    if sys.platform.startswith("linux"):
        return _linux_lacks_avx2()
    if sys.platform == "win32":
        return _windows_lacks_avx2()
    return False


# An extension compiled with AVX2 stops the interpreter with an illegal
# instruction on a CPU that lacks it. Raise an ImportError before loading it.
if _BUILT_WITH_AVX2 and _cpu_lacks_avx2():
    raise ImportError("this build of clustering needs a CPU with AVX2 and FMA")

from ._clustering import dbscan, hdbscan, kmeans  # noqa: E402

try:
    __version__ = version("clustering-cpp")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["__version__", "dbscan", "hdbscan", "kmeans"]
