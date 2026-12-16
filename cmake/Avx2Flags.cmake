# Sets CLUSTERING_AVX2_FLAGS to the compiler's switches for AVX2 with FMA, and
# CLUSTERING_COMPILER_SUPPORTS_AVX2 to whether the compiler accepts them.
# The top-level build and the Python extension build both include this file.
include(CheckCXXCompilerFlag)

if(MSVC)
    # cl and clang-cl. cl rejects -mavx2. /arch:AVX2 turns on FMA as well.
    set(CLUSTERING_AVX2_FLAGS /arch:AVX2)
    check_cxx_compiler_flag("/arch:AVX2" CLUSTERING_COMPILER_SUPPORTS_AVX2)
else()
    set(CLUSTERING_AVX2_FLAGS -mavx2 -mfma)
    check_cxx_compiler_flag("-mavx2" CLUSTERING_COMPILER_SUPPORTS_AVX2)
endif()
