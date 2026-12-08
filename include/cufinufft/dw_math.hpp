#ifndef CUFINUFFT_DW_MATH_HPP
#define CUFINUFFT_DW_MATH_HPP

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuComplex.h>
#include <cuda_runtime.h>
#define CUFINUFFT_DW_HD        __host__ __device__ __forceinline__
#define CUFINUFFT_DW_CONSTEXPR __host__ __device__ constexpr
#else
#define CUFINUFFT_DW_HD        inline
#define CUFINUFFT_DW_CONSTEXPR constexpr
#endif

namespace cufinufft {
namespace dwmath {

// Maximum kernel width supported by eval_kernel_vec_horner_dw (sigma = 2.0).
inline constexpr int DW_HORNER_MAX_NS    = 12;
// Minimum FP32:FP64 throughput ratio for selecting the double-word fast path.
inline constexpr int LOW_FP64_PERF_RATIO = 16;

// IEEE-754 binary64/binary32 exponent constants for bit-level conversion.
inline constexpr int kExpBiasDiff        = 1023 - 127;
inline constexpr int kDblBiasPlusMant    = 1023 + 52;

// Double-word (float-float) pair representing hi + lo with |lo| <= 0.5 * ulp(hi).
// Provides ~48-49 bits of significand (~1e-14 relative accuracy) in FP32
// arithmetic for GPUs with high FP32:FP64 throughput ratios.
struct dw {
  float hi;
  float lo;
};

struct dwc {
  dw re;
  dw im;
};

// Compile-time split of a binary64 constant into a normalized float-float pair
// for initializing constexpr coefficient tables.
CUFINUFFT_DW_CONSTEXPR dw dw_c(double v) noexcept {
  const float hi = static_cast<float>(v);
  const float lo = static_cast<float>(v - static_cast<double>(hi));
  return {hi, lo};
}

// Explicit IEEE-754 round-to-nearest-even primitives to prevent -fmad contraction
// from breaking error-free transformations on device.
CUFINUFFT_DW_HD float dw_fadd(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
  return __fadd_rn(a, b);
#else
  return a + b;
#endif
}

CUFINUFFT_DW_HD float dw_fsub(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
  return __fsub_rn(a, b);
#else
  return a - b;
#endif
}

CUFINUFFT_DW_HD float dw_fmul(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}

CUFINUFFT_DW_HD float dw_fmaf(float a, float b, float c) noexcept {
#if defined(__CUDA_ARCH__)
  return __fmaf_rn(a, b, c);
#else
  return std::fmaf(a, b, c);
#endif
}

CUFINUFFT_DW_HD float dw_rintf(float a) noexcept {
#if defined(__CUDA_ARCH__)
  return rintf(a);
#else
  return std::rintf(a);
#endif
}

CUFINUFFT_DW_HD long long dw_float_to_ll_rn(float a) noexcept {
#if defined(__CUDA_ARCH__)
  return __float2ll_rn(a);
#else
  return std::llrintf(a);
#endif
}

CUFINUFFT_DW_HD std::uint64_t dw_double_to_u64(double x) noexcept {
#if defined(__CUDA_ARCH__)
  return static_cast<std::uint64_t>(__double_as_longlong(x));
#else
  std::uint64_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

CUFINUFFT_DW_HD std::uint32_t dw_float_to_u32(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(x);
#else
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

CUFINUFFT_DW_HD float dw_u32_to_float(std::uint32_t u) noexcept {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
#endif
}

// Knuth's TwoSum (exact for non-overflowing inputs).
CUFINUFFT_DW_HD dw two_sum(float a, float b) noexcept {
  const float s = dw_fadd(a, b);
  const float v = dw_fsub(s, a);
  const float e = dw_fadd(dw_fsub(a, dw_fsub(s, v)), dw_fsub(b, v));
  return {s, e};
}

// Dekker's FastTwoSum (exact when |a| >= |b| or a == 0).
CUFINUFFT_DW_HD dw quick_two_sum(float a, float b) noexcept {
  const float s = dw_fadd(a, b);
  const float e = dw_fsub(b, dw_fsub(s, a));
  return {s, e};
}

// FMA-based TwoProd (exact for non-overflowing/underflowing inputs).
CUFINUFFT_DW_HD dw two_prod(float a, float b) noexcept {
  const float p = dw_fmul(a, b);
  const float e = dw_fmaf(a, b, -p);
  return {p, e};
}

// Accurate DW + DW (Joldes, Muller & Popescu 2017, Alg. 6; rel. err <= 3 u^2 + 13 u^3).
CUFINUFFT_DW_HD dw dw_add(dw a, dw b) noexcept {
  const dw s    = two_sum(a.hi, b.hi);
  const dw t    = two_sum(a.lo, b.lo);
  const float c = dw_fadd(s.lo, t.hi);
  const dw v    = quick_two_sum(s.hi, c);
  const float w = dw_fadd(t.lo, v.lo);
  return quick_two_sum(v.hi, w);
}

// FMA-based DW * DW (Joldes et al. 2017, Alg. 12; rel. err <= 4 u^2).
CUFINUFFT_DW_HD dw dw_mul(dw a, dw b) noexcept {
  const dw p    = two_prod(a.hi, b.hi);
  const float t = dw_fmaf(a.hi, b.lo, dw_fmul(a.lo, b.hi));
  const float c = dw_fadd(p.lo, t);
  return quick_two_sum(p.hi, c);
}

// DW fused multiply-add: a * b + c.
CUFINUFFT_DW_HD dw dw_fma(dw a, dw b, dw c) noexcept { return dw_add(dw_mul(a, b), c); }

// Complex DW multiplied by real DW.
CUFINUFFT_DW_HD dwc dwc_mul_dw(dwc a, dw b) noexcept {
  return {dw_mul(a.re, b), dw_mul(a.im, b)};
}

// Bit-level conversion of x * 2^exp_shift from binary64 to normalized dw using
// integer and FP32 operations. Preserves 49 bits of significand with
// |lo| <= 0.5 * ulp(hi) for scaled magnitudes |v| >= 2^-83 (and normal
// |v| < 2^127; for 2^-126 <= |v| < 2^-83, lo flushes to 0 when its exponent
// would underflow binary32 normal range).
CUFINUFFT_DW_HD dw dw_from_double_scaled(double x, int exp_shift) noexcept {
  const std::uint64_t u = dw_double_to_u64(x);
  const int e_dbl       = static_cast<int>((u >> 52) & 0x7FFULL);
  if (e_dbl == 0) return {0.0f, 0.0f}; // zero or subnormal double
  const std::uint32_t sign = static_cast<std::uint32_t>((u >> 32) & 0x80000000ULL);
  const std::uint64_t mant = u & 0x000FFFFFFFFFFFFFULL;
  if (e_dbl == 0x7FF) {
    const std::uint32_t payload = (mant != 0ULL) ? 0x00400000U : 0U;
    return {dw_u32_to_float(sign | 0x7F800000U | payload), 0.0f};
  }
  const int e_shifted = e_dbl + exp_shift;
  // Normal float exponent e_flt = e_shifted - kExpBiasDiff must stay in [1, 253]
  // so that round-up carry at mant>>29 == 0x7FFFFF lands at most at e_flt = 254.
  if (e_shifted <= kExpBiasDiff) return {0.0f, 0.0f};
  if (e_shifted >= kExpBiasDiff + 254) return {dw_u32_to_float(sign | 0x7F800000U), 0.0f};

  const std::uint32_t lo_raw   = static_cast<std::uint32_t>(mant & 0x1FFFFFFFULL);
  const std::uint32_t round_up = (lo_raw >= 0x10000000U) ? 1U : 0U;
  const std::uint32_t hi_mag =
      (static_cast<std::uint32_t>(e_shifted - kExpBiasDiff) << 23) |
      static_cast<std::uint32_t>(mant >> 29);
  const float hi = dw_u32_to_float(sign | (hi_mag + round_up));

  const std::int32_t lo_signed =
      static_cast<std::int32_t>(lo_raw) - static_cast<std::int32_t>(round_up << 29);
  if (lo_signed == 0) return {hi, 0.0f};
  const std::uint32_t lo_bits = dw_float_to_u32(static_cast<float>(lo_signed));
  const int lo_exp =
      static_cast<int>((lo_bits >> 23) & 0xFFU) + (e_shifted - kDblBiasPlusMant);
  if (lo_exp <= 0) return {hi, 0.0f};
  const float lo = dw_u32_to_float(
      ((lo_bits & 0x807FFFFFU) ^ sign) | (static_cast<std::uint32_t>(lo_exp) << 23));
  return {hi, lo};
}

CUFINUFFT_DW_HD dw dw_from_double(double x) noexcept {
  return dw_from_double_scaled(x, 0);
}

CUFINUFFT_DW_HD double dw_to_double(dw a) noexcept {
  return static_cast<double>(a.hi) + static_cast<double>(a.lo);
}

// Convert a prescaled double-word value v = value_true * 2^(-e_max) (with |v| < 1.01)
// into redundant two-limb int64 fixed-point representation (qh, ql) where
// qh + ql * 2^(-B) ~= v * 2^B and pow2B = 2^B (30 <= B <= 45).
CUFINUFFT_DW_HD void dw_to_fp_limbs(dw v, float pow2B, long long &qh,
                                    long long &ql) noexcept {
  const float hi_s    = dw_fmul(v.hi, pow2B);
  const float hi_int  = dw_rintf(hi_s);
  const float hi_frac = dw_fsub(hi_s, hi_int); // exact, in [-0.5, 0.5]
  const float lo_s    = dw_fmul(v.lo, pow2B);
  const float lo_int  = dw_rintf(lo_s);
  const float lo_frac = dw_fsub(lo_s, lo_int); // exact, in [-0.5, 0.5]
  qh                  = dw_float_to_ll_rn(hi_int) + dw_float_to_ll_rn(lo_int);
  ql                  = dw_float_to_ll_rn(dw_fmul(hi_frac, pow2B)) +
                        dw_float_to_ll_rn(dw_fmul(lo_frac, pow2B));
}

// Convert a prescaled double-word value v = value_true * 2^(-e_max) (with |v| < 1.01)
// into a single int64 fixed-point value approximating v * 2^B where pow2B = 2^B
// (24 <= B <= 61). Because v.hi has 24 significand bits, v.hi * 2^B is an exact
// integer whenever |v.hi| >= 2^(23 - B) (<= 0.5 LSB error); for smaller |v.hi|,
// separate rounding of hi and lo bounds the total error to <= 0.75 LSB.
CUFINUFFT_DW_HD long long dw_to_i64_single(dw v, float pow2B) noexcept {
  return dw_float_to_ll_rn(dw_fmul(v.hi, pow2B)) +
         dw_float_to_ll_rn(dw_fmul(v.lo, pow2B));
}

// Evaluate sigma = 2.0 ES Horner kernel vector ker[0..w-1] in double-word arithmetic
// for w in [2, DW_HORNER_MAX_NS], matching eval_kernel_vec_horner<double, w>(..., 2.0).
template<int w>
CUFINUFFT_DW_HD void eval_kernel_vec_horner_dw(dw *ker, double x_in) noexcept {
  static_assert(w >= 2 && w <= DW_HORNER_MAX_NS,
                "eval_kernel_vec_horner_dw supports kernel widths 2 <= w <= "
                "DW_HORNER_MAX_NS");
#if defined(__CUDA_ARCH__)
  const double z_d = __fma_rn(2.0, x_in, static_cast<double>(w - 1));
#else
  const double z_d = std::fma(2.0, x_in, static_cast<double>(w - 1));
#endif
  const dw z = dw_from_double(z_d);
#include "cufinufft/contrib/ker_horner_dw_allw_loop.inc"
}

#if defined(__CUDACC__)
CUFINUFFT_DW_HD dwc dwc_from_double_scaled(const cuDoubleComplex &z,
                                           int exp_shift) noexcept {
  return {dw_from_double_scaled(z.x, exp_shift), dw_from_double_scaled(z.y, exp_shift)};
}
#endif

} // namespace dwmath
} // namespace cufinufft

#undef CUFINUFFT_DW_HD
#undef CUFINUFFT_DW_CONSTEXPR

#endif // CUFINUFFT_DW_MATH_HPP
