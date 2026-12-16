#pragma once

/**
 * @brief Forces the function it prefixes to be inlined, on every supported compiler.
 *
 * The SIMD kernels are written to be inlined into their callers, so loop bounds and strides
 * fold to constants there. GCC and Clang spell the request `[[gnu::always_inline]]`. MSVC
 * spells it `[[msvc::forceinline]]` and warns about an attribute it does not know.
 */
#if defined(_MSC_VER) && !defined(__clang__)
#define CLUSTERING_ALWAYS_INLINE [[msvc::forceinline]]
#else
#define CLUSTERING_ALWAYS_INLINE [[gnu::always_inline]]
#endif
