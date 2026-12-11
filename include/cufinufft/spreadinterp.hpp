#ifndef __CUSPREADINTERP_H__
#define __CUSPREADINTERP_H__

#include <cmath>
#include <cstdint>
#include <cuda.h>
#include <cuda/std/array>
#include <cuda/std/tuple>
#include <thrust/sequence.h>

#include <cufinufft/contrib/helper_cuda.h>
#include <cufinufft/cufinufft_plan_t.hpp>
#include <cufinufft/heuristics.hpp>
#include <cufinufft/intrinsics.hpp>
#include <cufinufft/utils.hpp>
#include <finufft_common/kernel.h>
#include <finufft_common/spread_opts.h>

namespace cufinufft {
namespace spreadinterp {

using namespace cufinufft::utils;
using namespace cufinufft::common;
// ^^ pulls in cufinufft_set_shared_memory + shared_memory_required (heuristics.hpp).
// Per-method headers below call them unqualified.

/* --------------------------- Shared Helpers ---------------------------- */

template<typename T>
constexpr __forceinline__ __device__ T cudaFMA(const T a, const T b, const T c) {
  if constexpr (std::is_same_v<T, float>) {
    // fused multiply-add, round to nearest even
    return __fmaf_rn(a, b, c);
  } else if constexpr (std::is_same_v<T, double>) {
    // fused multiply-add, round to nearest even
    return __fma_rn(a, b, c);
  }
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "Only float and double are supported.");
  return std::fma(a, b, c);
}

/**
 * local NU coord fold+rescale macro: does the following affine transform to x:
 *   ((x+PI) mod 2PI) * N / (2PI)    in [0,N)
 */
template<typename T>
constexpr __forceinline__ __host__ __device__ T fold_rescale(T x, int N) {
  constexpr auto x2pi = T(0.159154943091895345554011992339482617);
  constexpr auto half = T(0.5);
#if defined(__CUDA_ARCH__)
  if constexpr (std::is_same_v<T, float>) {
    // fused multiply-add, round to nearest even
    auto result = cudaFMA(x, x2pi, half);
    // subtract, round down
    result = __fsub_rd(result, floorf(result));
    // multiply, round down
    return __fmul_rd(result, static_cast<T>(N));
  } else if constexpr (std::is_same_v<T, double>) {
    // fused multiply-add, round to nearest even
    auto result = cudaFMA(x, x2pi, half);
    // subtract, round down
    result = __dsub_rd(result, floor(result));
    // multiply, round down
    return __dmul_rd(result, static_cast<T>(N));
  } else {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "Only float and double are supported.");
    return 0;
  }
#else
  const auto result = std::fma(x, x2pi, half);
  return (result - std::floor(result)) * static_cast<T>(N);
#endif
}

template<typename T, int ns>
__forceinline__ __device__ void evaluate_kernel_vector(T *ker, const T *coeffs, const T x,
                                                       const int nc)
/* Fill ker[] with Horner piecewise poly approx to the kernel at x_j = x + j,
   for j=0,..,ns-1. Thus x in [-ns/2,-ns/2+1].
   coeffs[k*ns + j] = k'th coeff of panel j, made by fit_horner_coeffs.
   nc = # coeffs per panel from fit_horner_coeffs, read at run time.
   Must match CPU evaluate_kernel_vector.
   Fitted coeffs replace the 2018 hardwired ones, Barbone 12/26.
*/
{
  const auto z = cudaFMA(T(2), x, T(ns - 1)); // scale so local grid offset z in [-1,1]
#pragma unroll
  for (int j = 0; j < ns; ++j) {
    T res = coeffs[j];
#pragma unroll 4
    for (int k = 1; k < nc; ++k) res = cudaFMA(res, z, coeffs[k * ns + j]);
    ker[j] = res;
  }
}

// Given grid sizes (via nf123) and bin sizes, compute the number of bins
// along every axis.
template<int ndim>
inline __host__ __device__ auto get_nbins(cuda::std::array<int, 3> nf123,
                                          cuda::std::array<int, 3> binsizes) {
  cuda::std::array<int, 3> nbins{1, 1, 1};
  for (int idim = 0; idim < ndim; ++idim)
    nbins[idim] = 1 + (nf123[idim] - 1) / binsizes[idim]; // ceil(nf/bin), no int overflow
  return nbins;
}

inline __host__ __device__ std::int64_t nbins_total(
    const cuda::std::array<int, 3> &nbins) {
  // product in int64: the int product overflows at 2048^3 bins
  return std::int64_t(nbins[0]) * nbins[1] * nbins[2];
}

// Checked fine-grid product against the MAX_NF allocation guard. Rejects a nonpositive
// factor or one past MAX_NF / product before the multiply, so the product never
// overflows past the guard (issue #890). Throws FINUFFT_ERR_MAXNALLOC.
inline std::int64_t nf_product_checked(const cuda::std::array<std::int64_t, 3> &nf123,
                                       int dim) {
  std::int64_t nf = 1;
  for (int idim = 0; idim < dim; ++idim) {
    if (nf123[idim] <= 0 || nf123[idim] > MAX_NF / nf) // product stays <= MAX_NF
      throw finufft::exception(FINUFFT_ERR_MAXNALLOC);
    nf *= nf123[idim];
  }
  return nf;
}

// For the current nonuniform point (given via idx), compute the set of
// start indices of the spreading/interpolation area in the locally stored subgrid.
// Also compute the kernel values to use in spreading/interpolation.
template<typename T, int ndim, int ns>
__forceinline__ __device__ auto get_kerval_and_local_start(
    int idx, cuda::std::array<const T *, 3> xyz, cuda::std::array<int, 3> nf,
    cuda::std::array<int, ndim> offset, const T *coeffs, const int nc) {
  constexpr auto ns_2f = T(ns * .5);
  cuda::std::array<cuda::std::array<T, ns>, ndim> ker;
  cuda::std::array<int, ndim> start;
  cuda::std::array<T, ndim> rescaled;
  for (int idim = 0; idim < ndim; ++idim) // all loads first, to overlap their latency
    rescaled[idim] = fold_rescale(loadReadOnly(xyz[idim] + idx), nf[idim]);
  for (int idim = 0; idim < ndim; ++idim) {
    const auto s = int(std::ceil(rescaled[idim] - ns_2f));
    evaluate_kernel_vector<T, ns>(&ker[idim][0], coeffs, T(s) - rescaled[idim], nc);
    start[idim] = s - offset[idim];
  }
  return cuda::std::make_tuple(ker, start);
}

// For the current nonuniform point (given via idx), compute the set of
// start indices of the spreading/interpolation area in the locally stored subgrid.
// Also compute the kernel values to use in spreading/interpolation.
// (Version for nonunifom-points-driven algorithm.)
template<typename T, int ndim, int ns>
__forceinline__ __device__ auto get_kerval_and_startpos_nuptsdriven(
    int idx, cuda::std::array<const T *, 3> xyz, cuda::std::array<int, 3> nf,
    const T *coeffs, const int nc) {
  constexpr auto ns_2f = T(ns * .5);
  cuda::std::array<cuda::std::array<T, ns>, ndim> ker;
  cuda::std::array<int, ndim> start;
  cuda::std::array<T, ndim> rescaled;
  for (size_t idim = 0; idim < ndim; ++idim) // all loads first, to overlap their latency
    rescaled[idim] = fold_rescale(loadReadOnly(xyz[idim] + idx), nf[idim]);
  for (size_t idim = 0; idim < ndim; ++idim) {
    const auto s = int(std::ceil(rescaled[idim] - ns_2f));
    evaluate_kernel_vector<T, ns>(&ker[idim][0], coeffs, T(s) - rescaled[idim], nc);
    start[idim] = s + ((s < 0) ? nf[idim] : 0);
  }
  return cuda::std::make_tuple(ker, start);
}

template<int ndim>
__device__ auto compute_offset(const int bidx, const cuda::std::array<int, 3> &nbins,
                               const cuda::std::array<int, 3> &binsizes) {
  cuda::std::array<int, ndim> offset;
  int tmp = bidx;
  for (int idim = 0; idim + 1 < ndim; ++idim) {
    offset[idim] = (tmp % nbins[idim]) * binsizes[idim];
    tmp /= nbins[idim];
  }
  // last dimension can be done more cheaply
  offset[ndim - 1] = tmp * binsizes[ndim - 1];
  return offset;
}

// For the current nonuniform point (given via idx), compute the flat index
// of the bin it falls into. Integer division, exactly consistent with the
// cell the spread/interp kernels derive from the same coordinate: a float
// reciprocal-multiply here misassigns boundary points by up to 2 cells at
// nf ~ 2^24, overflowing the ns/2-padded tile of the subprob-style kernels.
template<int ndim, typename T>
__device__ int compute_bin_index(
    int idx, cuda::std::array<int, 3> nf, cuda::std::array<int, 3> binsizes,
    cuda::std::array<int, 3> nbins, cuda::std::array<const T *, 3> xyz) {
  int binidx = 0;
  int stride = 1;
  for (int idim = 0; idim < ndim; ++idim) {
    const T rescaled = fold_rescale(loadReadOnly(xyz[idim] + idx), nf[idim]);
    int bin          = int(rescaled) / binsizes[idim];
    bin              = bin >= nbins[idim] ? nbins[idim] - 1 : bin;
    bin              = bin < 0 ? 0 : bin;
    binidx += bin * stride;
    stride *= nbins[idim];
  }
  return binidx;
}

// Given bin sizes and kernel support, compute the size of a padded subgrid.
template<int ndim, int ns>
__device__ auto get_padded_subgrid_info(const cuda::std::array<int, 3> &binsizes) {
  constexpr auto rounded_ns = ((ns + 1) / 2) * 2;
  cuda::std::array<int, ndim> padded_size;
  int total = 1;
  for (int idim = 0; idim < ndim; ++idim) {
    padded_size[idim] = binsizes[idim] + rounded_ns;
    total *= padded_size[idim];
  }
  return cuda::std::make_tuple(padded_size, total);
}

// Given a flat index in a local padded subgrid, compute its location in the global grid.
template<int ndim, int ns>
__device__ int output_index_from_flat_local_index(
    int flatidx, const cuda::std::array<int, ndim> &padded_size,
    const cuda::std::array<int, ndim> &offset, const cuda::std::array<int, 3> &nf) {
  constexpr auto ns_2 = (ns + 1) / 2;

  int outidx    = 0;
  int outstride = 1;
  for (int idim = 0; idim < ndim; ++idim) {
    int idx0 = flatidx % padded_size[idim];
    int idx  = idx0 + offset[idim] - ns_2;
    idx      = idx < 0 ? idx + nf[idim] : (idx >= nf[idim] ? idx - nf[idim] : idx);
    outidx += idx * outstride;
    outstride *= nf[idim];
    flatidx /= padded_size[idim];
  }
  return outidx;
}

/* ------------------------- Interpolation section ------------------------------ */

// Iterates over all locations in a local subgrid, and for all pairs of
// corresponding local and global pixels, calls the provided function.
// Useful for copying between global and local grids.
template<typename T, int ndim, int ns, typename Func>
__device__ void shared_mem_copy_helper(cuda::std::array<int, 3> binsizes,
                                       cuda::std::array<int, ndim> offset,
                                       cuda::std::array<int, 3> nf, Func func) {
  constexpr auto ns_2 = (ns + 1) / 2;

  auto [padded_size, N] = get_padded_subgrid_info<ndim, ns>(binsizes);

  for (int n = threadIdx.x; n < N; n += blockDim.x) {
    bool in_region = true;
    int flatidx    = n;
    int globidx    = 0;
    int globstride = 1;
    for (int idim = 0; idim < ndim; ++idim) {
      int idx0 = flatidx % padded_size[idim];
      int idx  = idx0 + offset[idim] - ns_2;
      if (idx >= nf[idim] + ns_2) in_region = false;
      idx = idx < 0 ? idx + nf[idim] : (idx >= nf[idim] ? idx - nf[idim] : idx);
      globidx += idx * globstride;
      globstride *= nf[idim];
      flatidx /= padded_size[idim];
    }
    if (in_region)
      func(n, globidx); // atomicAddComplexGlobal<T>(fw + outidx, fwshared[n]);
  }
}

/* ------------------------- Spreading section ------------------------------ */

// FIXME unify the next two functions and templatize on a lambda?
template<typename T, int ndim>
__global__ FINUFFT_FLATTEN void calc_bin_size_noghost(
    const int M, const cuda::std::array<int, 3> nf,
    const cuda::std::array<int, 3> binsizes, const cuda::std::array<int, 3> nbins,
    int *FINUFFT_RESTRICT bin_size, const cuda::std::array<const T *, 3> xyz,
    int *FINUFFT_RESTRICT sortidx) {
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < M;
       i += gridDim.x * blockDim.x) {
    const int binidx = compute_bin_index<ndim>(i, nf, binsizes, nbins, xyz);
    const int oldidx = atomicAdd(&bin_size[binidx], 1);
    storeCacheStreaming(sortidx + i, oldidx);
  }
}

template<typename T, int ndim>
__global__ FINUFFT_FLATTEN void calc_inverse_of_global_sort_idx(
    const int M, const cuda::std::array<int, 3> binsizes,
    const cuda::std::array<int, 3> nbins, const int *FINUFFT_RESTRICT bin_startpts,
    const int *FINUFFT_RESTRICT sortidx, const cuda::std::array<const T *, 3> xyz,
    int *FINUFFT_RESTRICT index, const cuda::std::array<int, 3> nf) {
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < M;
       i += gridDim.x * blockDim.x) {
    const int binidx = compute_bin_index<ndim>(i, nf, binsizes, nbins, xyz);
    storeCacheStreaming(
        index + loadReadOnly(bin_startpts + binidx) + loadReadOnly(sortidx + i), i);
  }
}

// ceil(n / b) for n >= 0 and b >= 1: 0 at n = 0, no overflow near INT_MAX.
inline __host__ __device__ int ceil_div(int n, int b) { return n / b + (n % b != 0); }

// `static` (not `inline`) so each TU gets a uniquely-named kernel symbol;
// otherwise, with RDC off, every TU that includes this header registers a
// kernel with the same mangled name and the CUDA Runtime emits a
// "Duplicate entry kernels" warning at first launch (compute-sanitizer
// reports it as an error). Templated kernels above don't have the issue
// because vague-linkage lets the linker fold the duplicates.
static __global__ void calc_subprob(
    const int *FINUFFT_RESTRICT bin_size, int *FINUFFT_RESTRICT num_subprob,
    const int maxsubprobsize, const std::int64_t numbins) {
  for (std::int64_t i = threadIdx.x + blockIdx.x * blockDim.x; i < numbins;
       i += gridDim.x * blockDim.x) {
    // ceil(bin_size / maxsubprobsize): the +b-1 form overflows int near 2^31
    num_subprob[i] = ceil_div(loadReadOnly(bin_size + i), maxsubprobsize);
  }
}
static __global__ void map_b_into_subprob(
    int *FINUFFT_RESTRICT d_subprob_to_bin, const int *FINUFFT_RESTRICT d_subprobstartpts,
    const int *FINUFFT_RESTRICT d_numsubprob, const std::int64_t numbins) {
  for (std::int64_t i = threadIdx.x + blockIdx.x * blockDim.x; i < numbins;
       i += gridDim.x * blockDim.x) {
    for (int j = 0; j < loadReadOnly(d_numsubprob + i); j++) {
      d_subprob_to_bin[loadReadOnly(d_subprobstartpts + i) + j] = int(i);
    }
  }
}

/* ---- Per-method __global__ kernels and host drivers moved out ----
 * spread/interp kernels now live alongside their dispatch glue in
 * src/cuda/{spread,interp}_*.cuh.
 */

} // namespace spreadinterp
} // namespace cufinufft
#endif
