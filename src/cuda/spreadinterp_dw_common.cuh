// Shared double-word (float-float) kernel evaluation and dispatch helpers
// for deterministic spreading on low-FP64 GPUs.

#pragma once

#include <cmath>

#include <cufinufft/cufinufft_plan_t.hpp>
#include <cufinufft/dw_math.hpp>
#include <cufinufft/intrinsics.hpp>
#include <cufinufft/spreadinterp.hpp>

namespace cufinufft {
namespace spreadinterp {

inline bool use_dw_path(const cufinufft_plan_t<double> &plan, int ns,
                        bool dw_safe) noexcept {
  return (ns <= dwmath::DW_HORNER_MAX_NS) &&
         plan.gpu.single_to_double_perf_ratio >= dwmath::LOW_FP64_PERF_RATIO &&
         plan.opts.gpu_kerevalmeth == 1 && plan.spopts.upsampfac == 2.0 && dw_safe;
}

// Per-dimension double-word sigma=2.0 kernel evaluation returning the unwrapped
// grid start index s. Evaluating each axis into an independent local array
// keeps the innermost unrolled axis (x) register-resident without spilling.
template<int ns>
__device__ __forceinline__ int eval_kerval_dim_dw(const double *coord_ptr, int idx,
                                                  int nf_dim, dwmath::dw (&ker)[ns]) {
  constexpr double ns_2f = ns * 0.5;
  const double rescaled  = fold_rescale(loadReadOnly(coord_ptr + idx), nf_dim);
  const int s            = int(std::ceil(rescaled - ns_2f));
  dwmath::eval_kernel_vec_horner_dw<ns>(ker, double(s) - rescaled);
  return s;
}

// Global start index for Method 1 (nupts-driven).
template<int ns>
__device__ __forceinline__ int eval_kerval_nuptsdriven_dim_dw(
    const double *coord_ptr, int idx, int nf_dim, dwmath::dw (&ker)[ns]) {
  const int s = eval_kerval_dim_dw<ns>(coord_ptr, idx, nf_dim, ker);
  return s + ((s < 0) ? nf_dim : 0);
}

// Local tile start index for Method 2 (subproblem). Produces bit-identical
// ker[] values to Method 1.
template<int ns>
__device__ __forceinline__ int eval_kerval_local_dim_dw(
    const double *coord_ptr, int idx, int nf_dim, int offset_dim, dwmath::dw (&ker)[ns]) {
  return eval_kerval_dim_dw<ns>(coord_ptr, idx, nf_dim, ker) - offset_dim;
}

} // namespace spreadinterp
} // namespace cufinufft
