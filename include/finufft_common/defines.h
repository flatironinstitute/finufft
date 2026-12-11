#pragma once

#ifdef __cplusplus
#include <cstdint>
// All indexing in library that potentially can exceed 2^31 uses 64-bit signed.
// This includes all calling arguments (eg M,N) that could be huge someday.
using BIGINT  = int64_t;
using UBIGINT = uint64_t;
#endif

/* IMPORTANT: for Windows compilers, you should add a line
        #define FINUFFT_DLL
   here if you are compiling/using FINUFFT as a DLL,
   in order to do the proper importing/exporting, or
   alternatively compile with -DFINUFFT_DLL or the equivalent
   command-line flag.  This is not necessary under MinGW/Cygwin, where
   libtool does the imports/exports automatically.
   Alternatively use include(GenerateExportHeader) and
   generate_export_header(finufft) to auto generate an header containing
   these defines.The main reason is that if msvc changes the way it deals
   with it in the future we just need to update cmake for it to work
   instead of having a check on the msvc version. */
#if defined(FINUFFT_DLL)
#if defined(_WIN32) || defined(__WIN32__)
#if defined(dll_EXPORTS)
#define FINUFFT_EXPORT __declspec(dllexport)
#else
#define FINUFFT_EXPORT __declspec(dllimport)
#endif
#else
#define FINUFFT_EXPORT __attribute__((visibility("default")))
#endif
#else
#define FINUFFT_EXPORT
#endif

#ifdef FINUFFT_BUILD_TESTS
#define FINUFFT_EXPORT_TEST FINUFFT_EXPORT
#else
#define FINUFFT_EXPORT_TEST
#endif

/* specify calling convention (Windows only)
   The cdecl calling convention is actually not the default in all but a very
   few C/C++ compilers.
   If the user code changes the default compiler calling convention, may need
   this when generating DLL. */
#if defined(_WIN32) || defined(_MSC_VER)
#define FINUFFT_CDECL __cdecl
#else
#define FINUFFT_CDECL
#endif

// common function attributes
#if defined(_MSC_VER)
#define FINUFFT_ALWAYS_INLINE __forceinline
#define FINUFFT_NEVER_INLINE  __declspec(noinline)
#define FINUFFT_FLATTEN
#define FINUFFT_RESTRICT    __restrict
#define FINUFFT_UNREACHABLE __assume(0)
#define FINUFFT_UNLIKELY(x) (x)
#define FINUFFT_LIKELY(x)   (x)
#elif defined(__GNUC__)
#define FINUFFT_ALWAYS_INLINE __attribute__((always_inline)) inline
#define FINUFFT_NEVER_INLINE  __attribute__((noinline))
#define FINUFFT_FLATTEN       __attribute__((flatten))
#define FINUFFT_RESTRICT      __restrict__
#define FINUFFT_UNREACHABLE   __builtin_unreachable()
#define FINUFFT_UNLIKELY(x)   __builtin_expect(!!(x), 0)
#define FINUFFT_LIKELY(x)     __builtin_expect(!!(x), 1)
#else
#define FINUFFT_ALWAYS_INLINE inline
#define FINUFFT_NEVER_INLINE
#define FINUFFT_FLATTEN
#define FINUFFT_RESTRICT
#define FINUFFT_UNREACHABLE
#define FINUFFT_UNLIKELY(x) (x)
#define FINUFFT_LIKELY(x)   (x)
#endif

// Marks a function for host and device code when nvcc compiles it. Empty otherwise.
#if defined(__CUDACC__)
#define FINUFFT_HOST_DEVICE __host__ __device__
#else
#define FINUFFT_HOST_DEVICE
#endif

// Suppress auto-vectorization of the loop that follows. The bin-sort placement
// loops (spread.hpp) carry a dependence through counts[] that icpx before 2026.0
// vectorizes wrongly: it omits the AVX-512 conflict rank from the scatter index,
// so lanes sharing a bin collide. g++ and icpx 2026.0 leave these loops scalar.
#if defined(__INTEL_LLVM_COMPILER) && (__INTEL_LLVM_COMPILER < 20260000)
#define FINUFFT_NO_VECTORIZE_ON_INTEL _Pragma("clang loop vectorize(disable)")
#else
#define FINUFFT_NO_VECTORIZE_ON_INTEL
#endif

// Portable diagnostic push/pop and deprecation-warning suppression.
#if defined(__GNUC__)
#define FINUFFT_DIAGNOSTIC_PUSH _Pragma("GCC diagnostic push")
#define FINUFFT_DIAGNOSTIC_POP  _Pragma("GCC diagnostic pop")
#define FINUFFT_DISABLE_WARNING_DEPRECATED \
  _Pragma("GCC diagnostic ignored \"-Wdeprecated-declarations\"")
#elif defined(_MSC_VER)
#define FINUFFT_DIAGNOSTIC_PUSH            __pragma(warning(push))
#define FINUFFT_DIAGNOSTIC_POP             __pragma(warning(pop))
#define FINUFFT_DISABLE_WARNING_DEPRECATED __pragma(warning(disable : 4996))
#else
#define FINUFFT_DIAGNOSTIC_PUSH
#define FINUFFT_DIAGNOSTIC_POP
#define FINUFFT_DISABLE_WARNING_DEPRECATED
#endif

// Deprecation attribute for struct fields in C++14+ code, empty otherwise. The library
// copies the opts structs, and an implicit copy member reads every field, so its own
// sources build with FINUFFT_NO_DEPRECATED_FIELDS. A user's call site still warns.
#ifndef FINUFFT_DEPRECATED_FIELD
#if defined(__cplusplus) && __cplusplus >= 201402L && \
    !defined(FINUFFT_NO_DEPRECATED_FIELDS)
#define FINUFFT_DEPRECATED_FIELD(msg) [[deprecated(msg)]]
#else
#define FINUFFT_DEPRECATED_FIELD(msg)
#endif
#endif

// Deprecation attribute for enum values in C++14+ code, empty otherwise.
#if defined(__cplusplus) && __cplusplus >= 201402L
#define FINUFFT_DEPRECATED_ENUM(msg) [[deprecated(msg)]]
#else
#define FINUFFT_DEPRECATED_ENUM(msg)
#endif
