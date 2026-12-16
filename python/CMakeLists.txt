cmake_minimum_required(VERSION 3.22)
project(clustering_python)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/Avx2Flags.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CPM.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CitorDep.cmake)

nanobind_add_module(_clustering src/_bindings.cpp)

target_include_directories(
    _clustering
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_link_libraries(_clustering PRIVATE citor::citor)
target_compile_features(_clustering PRIVATE cxx_std_20)
# Keep citor's persistent workers spinning across pybench's inter-call gaps. The
# default 1 M cycle budget parks workers between calls and pays a futex round-trip on every
# wake; bumping to ~100 M cycles covers a benchmark loop without parking
# while still parking promptly when the harness finishes.
target_compile_definitions(
    _clustering
    PRIVATE
        CITOR_SPIN_AFTER_BULK_JOB_MAX_CYCLES=100000000ULL
        CITOR_SPIN_AFTER_BULK_JOB_MAX_ITERS=131072U
)

if(CLUSTERING_COMPILER_SUPPORTS_AVX2)
    target_compile_options(_clustering PRIVATE ${CLUSTERING_AVX2_FLAGS})
    target_compile_definitions(_clustering PRIVATE CLUSTERING_USE_AVX2)
    set(CLUSTERING_PY_AVX2 "True")
else()
    set(CLUSTERING_PY_AVX2 "False")
endif()

# The package reads this before it loads the extension, so an AVX2 build can
# refuse a CPU without AVX2 instead of crashing on an illegal instruction.
file(
    WRITE "${CMAKE_CURRENT_BINARY_DIR}/_build_config.py"
    "\"\"\"Build settings recorded by CMake. Generated file.\"\"\"\n\n"
    "AVX2 = ${CLUSTERING_PY_AVX2}\n"
)

# The extension and the generated file go inside the clustering package that
# scikit-build-core copies from python/clustering.
# The wheel takes only the `python` component (install.components in
# pyproject.toml). Without it the wheel also carries the install rules of
# citor: its headers and CMake package files, as top-level `include` and `lib`
# folders in site-packages.
install(TARGETS _clustering LIBRARY DESTINATION clustering COMPONENT python)
install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/_build_config.py"
    DESTINATION clustering
    COMPONENT python
)
