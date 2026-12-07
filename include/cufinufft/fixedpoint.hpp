#ifndef CUFINUFFT_FIXEDPOINT_HPP
#define CUFINUFFT_FIXEDPOINT_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include <cuComplex.h>
#include <cuda_runtime.h>
#include <thrust/transform_reduce.h>

#include <cufinufft/dw_math.hpp>
#include <cufinufft/types.hpp>
#include <cufinufft/utils.hpp> // SM < 60 atomicAdd_block fallback

namespace cufinufft {
namespace fixedpoint {

static_assert(sizeof(long long) == 8 && sizeof(unsigned long long) == 8,
              "fixedpoint.hpp requires 64-bit long long");

// Fixed-point grid cell accumulators:
//   fp_cell_1limb: 2 x int64 (16 bytes; used by float and 1-limb double)
//   fp_cell_2limb: 4 x int64 redundant two-limb per component (32 bytes; 2-limb double)
struct alignas(16) fp_cell_1limb {
  long long re;
  long long im;
};
static_assert(sizeof(fp_cell_1limb) == 2 * sizeof(cuda_complex<float>) &&
                  sizeof(fp_cell_1limb) == sizeof(cuda_complex<double>),
              "fp_cell_1limb must be 16 bytes");

struct alignas(16) fp_cell_2limb {
  long long re_hi;
  long long re_lo;
  long long im_hi;
  long long im_lo;
};
static_assert(sizeof(fp_cell_2limb) == 2 * sizeof(cuda_complex<double>),
              "fp_cell_2limb must be 32 bytes");

template<typename T>
using fp_complex = std::conditional_t<
    std::is_same_v<T, float>, fp_cell_1limb,
    std::conditional_t<std::is_same_v<T, double>, fp_cell_2limb, void>>;

inline int ceil_log2_i64(std::int64_t n) noexcept {
  if (n <= 1) return 0;
  std::uint64_t v = static_cast<std::uint64_t>(n - 1);
  int bits        = 0;
  while (v > 0ULL) {
    v >>= 1;
    ++bits;
  }
  return bits;
}

template<typename T> struct fp_scale;

template<> struct fp_scale<float> {
  float prescale1  = 1.0f; // 2^sh1 (normal power of 2)
  float prescale2  = 1.0f; // 2^sh2 (normal power of 2), sh1 + sh2 = B - e_max
  float inv_scale1 = 1.0f; // 2^(-sh1) (normal power of 2)
  float inv_scale2 = 1.0f; // 2^(-sh2) (normal power of 2), inv1 * inv2 = 2^(e_max - B)

  static fp_scale<float> compute(std::int64_t M, double c_max) noexcept {
    fp_scale<float> sc{};
    const int G        = ceil_log2_i64(std::max<std::int64_t>(M, 1)) + 2;
    const int B        = 63 - G;         // in [30, 61] for M <= INT32_MAX
    const int e_max    = std::ilogb(c_max) + 1;
    const int total_sh = B - e_max;      // in [-98, 210] across all finite float32
    const int sh1      = total_sh / 2;   // in [-49, 105]: always normal power of 2
    const int sh2      = total_sh - sh1; // in [-49, 105]: always normal power of 2
    sc.prescale1       = std::ldexp(1.0f, sh1);
    sc.prescale2       = std::ldexp(1.0f, sh2);
    sc.inv_scale1      = std::ldexp(1.0f, -sh1);
    sc.inv_scale2      = std::ldexp(1.0f, -sh2);
    return sc;
  }
};
static_assert(sizeof(fp_scale<float>) == 16, "fp_scale<float> must be 16 bytes");

template<> struct fp_scale<double> {
  int B            = 30;
  int exp_shift    = 0;
  double s_hi      = 1.0;
  double s_lo      = 1.0;
  double inv_s_hi  = 1.0;
  double inv_s_lo  = 1.0;
  double s1        = 1.0;
  double inv_s1    = 1.0;
  float pow2B      = 1.0f;
  float pow2B1     = 1.0f;
  bool dw_safe     = false;
  bool single_limb = false;

  static fp_scale<double> compute(std::int64_t M, double c_max, double c_mean_abs = 0.0,
                                  double tol = 0.0, int ndim = 1, int ns = 16) noexcept {
    fp_scale<double> sc{};
    const int G                   = ceil_log2_i64(std::max<std::int64_t>(M, 1)) + 2;
    // Cap B at 45 so l_rem < 2^45 < 2^53 stays exact in binary64 during
    // reconstruction and static_cast<double>(qh) is exact during quantization
    // (30 <= B <= 45 for M <= INT32_MAX, giving 60-90 bits across both limbs).
    constexpr int kMaxTwoLimbBits = 45;
    sc.B                          = std::min(63 - G, kMaxTwoLimbBits);
    const int B1                  = 63 - G; // 30 <= B1 <= 61 for M <= INT32_MAX
    const int e_max_raw           = std::ilogb(c_max) + 1;
    // Clamp lower exponent bound so s_hi = 2^(B - e_eff) never overflows binary64
    // even for subnormal c_max; the lower limb still resolves down to 2^(-1022 - B).
    const int e_eff               = std::max(e_max_raw, B1 - 1022);
    sc.exp_shift                  = -e_eff;
    sc.s_hi                       = std::ldexp(1.0, sc.B - e_eff);
    sc.s_lo                       = std::ldexp(1.0, sc.B);
    sc.inv_s_hi                   = std::ldexp(1.0, e_eff - sc.B);
    sc.inv_s_lo                   = std::ldexp(1.0, -sc.B);
    sc.s1                         = std::ldexp(1.0, B1 - e_eff);
    sc.inv_s1                     = std::ldexp(1.0, e_eff - B1);
    sc.pow2B                      = std::ldexp(1.0f, sc.B);
    sc.pow2B1                     = std::ldexp(1.0f, B1);
    // DW conversion flushes binary64 subnormals (e < -1022) to zero; require >= 72
    // bits of headroom above the subnormal boundary so inputs stay normal.
    constexpr int kMinDwExp       = -950;
    sc.dw_safe                    = (e_max_raw >= kMinDwExp && e_max_raw == e_eff);
    // Select 1-limb 16-byte accumulator (same footprint & atomic count as double2)
    // when quantization error stays >= 10x below requested tol even accounting for
    // the input dynamic range c_max / c_mean_abs and stencil support sqrt(ns^ndim).
    if (tol > 0.0 && e_max_raw == e_eff && c_mean_abs > 0.0 &&
        std::isfinite(c_mean_abs) && B1 >= 24) {
      const double dyn_ratio   = c_max / c_mean_abs;
      const double support_rms = std::sqrt(std::pow(static_cast<double>(ns), ndim));
      const double est_rel_err = std::ldexp(0.5, -B1) * dyn_ratio * support_rms;
      sc.single_limb           = (est_rel_err <= 0.1 * tol);
    }
    return sc;
  }
};

struct abs_stats {
  double max_abs;
  double sum_abs;
};

// Bitwise IEEE-754 max-abs reduction for float, faithfully propagating NaN
// (mapped to 0x7FC00000U > +Inf = 0x7F800000U) and +Inf.
struct float_max_bits_op {
  __host__ __device__ std::uint32_t operator()(
      const cuda_complex<float> &z) const noexcept {
    std::uint32_t ax = dwmath::dw_float_to_u32(z.x) & 0x7FFFFFFFU;
    std::uint32_t ay = dwmath::dw_float_to_u32(z.y) & 0x7FFFFFFFU;
    if (ax > 0x7F800000U) ax = 0x7FC00000U;
    if (ay > 0x7F800000U) ay = 0x7FC00000U;
    return (ax >= ay) ? ax : ay;
  }
};

struct u32_max_op {
  __host__ __device__ std::uint32_t operator()(std::uint32_t a,
                                               std::uint32_t b) const noexcept {
    return (a >= b) ? a : b;
  }
};

// Integer max-abs and FP32 sum-abs reduction for double.
// sum_abs is only used as a dynamic-range heuristic for 1-limb vs 2-limb selection;
// if inputs exceed float32 range, sum_abs overflows/underflows cleanly to 2-limb.
struct dbl_bits_stats {
  std::uint64_t max_bits;
  float sum_abs;
};

struct dbl_abs_stats_op {
  static __host__ __device__ __forceinline__ float bits_to_f32_abs(
      std::uint64_t u) noexcept {
    const int e = static_cast<int>(u >> 52);
    if (e <= dwmath::kExpBiasDiff) return 0.0f;
    if (e >= dwmath::kExpBiasDiff + 255) return dwmath::dw_u32_to_float(0x7F800000U);
    const std::uint32_t fbits =
        (static_cast<std::uint32_t>(e - dwmath::kExpBiasDiff) << 23) |
        static_cast<std::uint32_t>((u >> 29) & 0x7FFFFFU);
    return dwmath::dw_u32_to_float(fbits);
  }

  __host__ __device__ dbl_bits_stats operator()(
      const cuda_complex<double> &z) const noexcept {
    std::uint64_t ax = dwmath::dw_double_to_u64(z.x) & 0x7FFFFFFFFFFFFFFFULL;
    std::uint64_t ay = dwmath::dw_double_to_u64(z.y) & 0x7FFFFFFFFFFFFFFFULL;
    if (ax > 0x7FF0000000000000ULL) ax = 0x7FF8000000000000ULL;
    if (ay > 0x7FF0000000000000ULL) ay = 0x7FF8000000000000ULL;
    const std::uint64_t m = (ax >= ay) ? ax : ay;
    return {m, bits_to_f32_abs(ax) + bits_to_f32_abs(ay)};
  }
};

struct dbl_abs_stats_reduce_op {
  __host__ __device__ dbl_bits_stats operator()(const dbl_bits_stats &a,
                                                const dbl_bits_stats &b) const noexcept {
    return {(a.max_bits >= b.max_bits) ? a.max_bits : b.max_bits, a.sum_abs + b.sum_abs};
  }
};

template<typename T, typename Policy>
abs_stats compute_abs_stats(const cuda_complex<T> *d_arr, std::int64_t n, Policy policy) {
  if (n <= 0) return {0.0, 0.0};
  if constexpr (std::is_same_v<T, float>) {
    const std::uint32_t bits = thrust::transform_reduce(
        policy, d_arr, d_arr + n, float_max_bits_op{}, 0U, u32_max_op{});
    return {static_cast<double>(dwmath::dw_u32_to_float(bits)), 0.0};
  } else {
    const dbl_bits_stats init{0ULL, 0.0f};
    const dbl_bits_stats res = thrust::transform_reduce(
        policy, d_arr, d_arr + n, dbl_abs_stats_op{}, init, dbl_abs_stats_reduce_op{});
    double m = 0.0;
    std::memcpy(&m, &res.max_bits, sizeof(m));
    return {m, static_cast<double>(res.sum_abs)};
  }
}

__host__ __device__ __forceinline__ long long fp_double_to_ll_rn(double x) noexcept {
#if defined(__CUDA_ARCH__)
  return __double2ll_rn(x);
#else
  return std::llrint(x);
#endif
}

__device__ __forceinline__ void atomic_add_i64_global(long long *dst,
                                                      long long val) noexcept {
  atomicAdd(reinterpret_cast<unsigned long long *>(dst),
            static_cast<unsigned long long>(val));
}

__device__ __forceinline__ void atomic_add_i64_block(long long *dst,
                                                     long long val) noexcept {
  atomicAdd_block(reinterpret_cast<unsigned long long *>(dst),
                  static_cast<unsigned long long>(val));
}

__device__ __forceinline__ void fp_quantize_double_limbs(
    double x, double s_hi, double s_lo, long long &qh, long long &ql) noexcept {
  const double vs = x * s_hi;
  qh              = fp_double_to_ll_rn(vs);
  ql              = fp_double_to_ll_rn((vs - static_cast<double>(qh)) * s_lo);
}

// Prescale a complex float once per NUpt by 2^(B - e_max) using two normal
// power-of-2 multiplications so inner-loop values quantize directly with
// __float2ll_rn.
__device__ __forceinline__ cuda_complex<float> fp_prescale_float(
    const cuda_complex<float> &val, const fp_scale<float> &sc) noexcept {
  return make_cuFloatComplex((val.x * sc.prescale1) * sc.prescale2,
                             (val.y * sc.prescale1) * sc.prescale2);
}

// Global 64-bit integer atomic additions for prescaled float inputs.
__device__ __forceinline__ void fp_atomic_add_global(
    fp_cell_1limb *dst, const cuda_complex<float> &val) noexcept {
  const long long qre = dwmath::dw_float_to_ll_rn(val.x);
  const long long qim = dwmath::dw_float_to_ll_rn(val.y);
  atomic_add_i64_global(&dst->re, qre);
  atomic_add_i64_global(&dst->im, qim);
}

// Single-limb 16-byte fixed-point atomics for double precision when tol fits in 1 limb.
__device__ __forceinline__ void fp_atomic_add_d1_global(
    fp_cell_1limb *dst, const cuda_complex<double> &val, double s1) noexcept {
  const long long qre = fp_double_to_ll_rn(val.x * s1);
  const long long qim = fp_double_to_ll_rn(val.y * s1);
  atomic_add_i64_global(&dst->re, qre);
  atomic_add_i64_global(&dst->im, qim);
}

// Single-limb double-word atomics for double precision on low-FP64 GPUs
// (2 atomics per grid cell, 16 bytes/cell == sizeof(double2)).
__device__ __forceinline__ void fp_atomic_add_dw1_global(
    fp_cell_1limb *dst, const dwmath::dwc &val, float pow2B1) noexcept {
  const long long qre = dwmath::dw_to_i64_single(val.re, pow2B1);
  const long long qim = dwmath::dw_to_i64_single(val.im, pow2B1);
  atomic_add_i64_global(&dst->re, qre);
  atomic_add_i64_global(&dst->im, qim);
}

__device__ __forceinline__ void fp_atomic_add_global(
    fp_cell_2limb *dst, const cuda_complex<double> &val,
    const fp_scale<double> &sc) noexcept {
  long long qh_re, ql_re, qh_im, ql_im;
  fp_quantize_double_limbs(val.x, sc.s_hi, sc.s_lo, qh_re, ql_re);
  fp_quantize_double_limbs(val.y, sc.s_hi, sc.s_lo, qh_im, ql_im);
  atomic_add_i64_global(&dst->re_hi, qh_re);
  atomic_add_i64_global(&dst->re_lo, ql_re);
  atomic_add_i64_global(&dst->im_hi, qh_im);
  atomic_add_i64_global(&dst->im_lo, ql_im);
}

// Two-limb double-word atomics for double precision on low-FP64 GPUs.
__device__ __forceinline__ void fp_atomic_add_dw_global(
    fp_cell_2limb *dst, const dwmath::dwc &val, float pow2B) noexcept {
  long long qh_re, ql_re, qh_im, ql_im;
  dwmath::dw_to_fp_limbs(val.re, pow2B, qh_re, ql_re);
  dwmath::dw_to_fp_limbs(val.im, pow2B, qh_im, ql_im);
  atomic_add_i64_global(&dst->re_hi, qh_re);
  atomic_add_i64_global(&dst->re_lo, ql_re);
  atomic_add_i64_global(&dst->im_hi, qh_im);
  atomic_add_i64_global(&dst->im_lo, ql_im);
}

// SoA shared-memory atomic helpers: storing each 64-bit limb plane contiguously
// eliminates the 2x (16B) and 4x (32B) shared-memory bank stride aliasing of AoS
// fixed-point tiles on 64-bit block-scoped atomics.
__device__ __forceinline__ void fp_atomic_add_shared_soa(
    long long *sh_re, long long *sh_im, int idx,
    const cuda_complex<float> &val) noexcept {
  const long long qre = dwmath::dw_float_to_ll_rn(val.x);
  const long long qim = dwmath::dw_float_to_ll_rn(val.y);
  atomic_add_i64_block(sh_re + idx, qre);
  atomic_add_i64_block(sh_im + idx, qim);
}

__device__ __forceinline__ void fp_atomic_add_d1_shared_soa(
    long long *sh_re, long long *sh_im, int idx, const cuda_complex<double> &val,
    double s1) noexcept {
  const long long qre = fp_double_to_ll_rn(val.x * s1);
  const long long qim = fp_double_to_ll_rn(val.y * s1);
  atomic_add_i64_block(sh_re + idx, qre);
  atomic_add_i64_block(sh_im + idx, qim);
}

__device__ __forceinline__ void fp_atomic_add_dw1_shared_soa(
    long long *sh_re, long long *sh_im, int idx, const dwmath::dwc &val,
    float pow2B1) noexcept {
  const long long qre = dwmath::dw_to_i64_single(val.re, pow2B1);
  const long long qim = dwmath::dw_to_i64_single(val.im, pow2B1);
  atomic_add_i64_block(sh_re + idx, qre);
  atomic_add_i64_block(sh_im + idx, qim);
}

__device__ __forceinline__ void fp_atomic_add_shared_soa(
    long long *sh_re_hi, long long *sh_re_lo, long long *sh_im_hi, long long *sh_im_lo,
    int idx, const cuda_complex<double> &val, const fp_scale<double> &sc) noexcept {
  long long qh_re, ql_re, qh_im, ql_im;
  fp_quantize_double_limbs(val.x, sc.s_hi, sc.s_lo, qh_re, ql_re);
  fp_quantize_double_limbs(val.y, sc.s_hi, sc.s_lo, qh_im, ql_im);
  atomic_add_i64_block(sh_re_hi + idx, qh_re);
  atomic_add_i64_block(sh_re_lo + idx, ql_re);
  atomic_add_i64_block(sh_im_hi + idx, qh_im);
  atomic_add_i64_block(sh_im_lo + idx, ql_im);
}

__device__ __forceinline__ void fp_atomic_add_dw_shared_soa(
    long long *sh_re_hi, long long *sh_re_lo, long long *sh_im_hi, long long *sh_im_lo,
    int idx, const dwmath::dwc &val, float pow2B) noexcept {
  long long qh_re, ql_re, qh_im, ql_im;
  dwmath::dw_to_fp_limbs(val.re, pow2B, qh_re, ql_re);
  dwmath::dw_to_fp_limbs(val.im, pow2B, qh_im, ql_im);
  atomic_add_i64_block(sh_re_hi + idx, qh_re);
  atomic_add_i64_block(sh_re_lo + idx, ql_re);
  atomic_add_i64_block(sh_im_hi + idx, qh_im);
  atomic_add_i64_block(sh_im_lo + idx, ql_im);
}

// Flush a shared-memory fixed-point cell into global memory via integer atomics.
// Skipping zero limbs preserves exact bit-identity while reducing global atomic traffic.
__device__ __forceinline__ void fp_flush_to_global(fp_cell_1limb *dst,
                                                   const fp_cell_1limb &src) noexcept {
  if (src.re != 0LL) atomic_add_i64_global(&dst->re, src.re);
  if (src.im != 0LL) atomic_add_i64_global(&dst->im, src.im);
}

__device__ __forceinline__ void fp_flush_to_global(fp_cell_2limb *dst,
                                                   const fp_cell_2limb &src) noexcept {
  if (src.re_hi != 0LL) atomic_add_i64_global(&dst->re_hi, src.re_hi);
  if (src.re_lo != 0LL) atomic_add_i64_global(&dst->re_lo, src.re_lo);
  if (src.im_hi != 0LL) atomic_add_i64_global(&dst->im_hi, src.im_hi);
  if (src.im_lo != 0LL) atomic_add_i64_global(&dst->im_lo, src.im_lo);
}

// Signed reconstruction from 64-bit single-limb accumulator into float / double.
__host__ __device__ __forceinline__ double fp_reconstruct_single_double(
    long long acc, double inv_scale) noexcept {
  return static_cast<double>(acc) * inv_scale;
}

__host__ __device__ __forceinline__ float fp_reconstruct_float(
    long long acc, float inv_s1, float inv_s2) noexcept {
  return (static_cast<float>(acc) * inv_s1) * inv_s2;
}

// Portable exact floor(x / 2^k) for 0 <= k < 63 using unsigned shifts only,
// avoiding both implementation-defined negative right shifts in C++17 and
// signed left-shift UB.
constexpr __forceinline__ __host__ __device__ long long fp_floor_div_pow2(
    long long x, int k) noexcept {
  const auto ux = static_cast<unsigned long long>(x);
  if (x >= 0) return static_cast<long long>(ux >> k);
  return -static_cast<long long>((~ux) >> k) - 1LL;
}

// Signed two-limb reconstruction (<= 0.75 ulp) from 64-bit accumulators into double.
__host__ __device__ __forceinline__ double fp_reconstruct_scalar(
    long long H, long long L, int B, double inv_s_hi, double inv_s_lo) noexcept {
  static_assert(fp_floor_div_pow2(-1LL, 1) == -1LL && fp_floor_div_pow2(-3LL, 1) == -2LL,
                "Exact floor division by power of two required");
  constexpr int kHiSplitBits     = 26;
  constexpr double kHiSplitScale = static_cast<double>(1LL << kHiSplitBits);
  const long long carry          = fp_floor_div_pow2(L, B); // floor(L / 2^B)
  // Remainder in [0, 2^B), exact in double; unsigned arithmetic avoids signed UB.
  const long long l_rem          = static_cast<long long>(
      static_cast<unsigned long long>(L) - (static_cast<unsigned long long>(carry) << B));
  const long long h_tot = static_cast<long long>(
      static_cast<unsigned long long>(H) + static_cast<unsigned long long>(carry));
  // Centered split: inside valid accumulation bounds |h_tot| <= 0.63 * 2^63, so
  // h_tot + 2^25 cannot overflow int64_t (unsigned arithmetic also prevents signed
  // overflow UB on arbitrary inputs); h_bot lies in [-2^25, 2^25), keeping h_top == 0
  // for small negative cells.
  const long long h_shifted = static_cast<long long>(
      static_cast<unsigned long long>(h_tot) + (1ULL << (kHiSplitBits - 1)));
  const long long h_top = fp_floor_div_pow2(h_shifted, kHiSplitBits);
  const long long h_bot =
      static_cast<long long>(static_cast<unsigned long long>(h_tot) -
                             (static_cast<unsigned long long>(h_top) << kHiSplitBits));
  return (static_cast<double>(h_top) * kHiSplitScale +
          (static_cast<double>(h_bot) + static_cast<double>(l_rem) * inv_s_lo)) *
         inv_s_hi;
}

// Implemented and explicitly instantiated in src/cuda/fixedpoint.cu so the
// reconstruction kernels are registered once under RDC=OFF.
template<typename T>
void launch_fp_to_complex(const fp_complex<T> *src, cuda_complex<T> *dst, std::int64_t nf,
                          const fp_scale<T> &sc, cudaStream_t stream);

void launch_fp_single_to_double_inplace(cuda_complex<double> *buf, std::int64_t nf,
                                        double inv_s1, cudaStream_t stream);

} // namespace fixedpoint
} // namespace cufinufft

#endif // CUFINUFFT_FIXEDPOINT_HPP
