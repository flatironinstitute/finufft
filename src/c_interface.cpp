// public header
#include <finufft.h>
// private headers
#include <array>
#include <complex>
#include <finufft/plan.hpp> // (must come after complex.h)
#include <finufft_opts.h>
#include <memory>
#include <xsimd/xsimd.hpp>

using finufft::common::safe_finufft_call;

/* ---------------------------------------------------------------------------
   The 18 simple interfaces (= 3 dims * 3 types * {singlecall,many}) to FINUFFT.
   As of v1.2 these simply invoke the guru interface, through a helper layer.
   See ../docs/usage.rst or http://finufft.readthedocs.io for documentation
   all routines here.

   Authors: Andrea Malleo and Alex Barnett, 2019-2020.
   Safe namespacing, Barnett, May 2022.
   ---------------------------------------------------------------------------
*/

using f32   = float;
using cf32  = const float;
using f64   = double;
using cf64  = const double;
using c64   = std::complex<float>;
using cc64  = const std::complex<float>;
using c128  = std::complex<double>;
using cc128 = const std::complex<double>;
using i64   = BIGINT;
using ci64  = const BIGINT;

namespace {
// The tiers of the map in cmake/dispatch.cmake, widest first. The last is the floor ISA
// that the rest of the library builds for.
#if defined(FINUFFT_DISPATCH) && defined(__aarch64__)
// xsimd takes sve<N> only where the SVE vector length is N bits.
using tier_archs =
    xsimd::arch_list<xsimd::detail::sve<512>, xsimd::detail::sve<256>, xsimd::neon64>;
#elif defined(FINUFFT_DISPATCH)
// xsimd checks AVX2+FMA for v3 and the AVX-512BW bit for v4; every CPU with those bits
// also has the rest of its level.
using tier_archs =
    xsimd::arch_list<xsimd::avx512bw, xsimd::fma3<xsimd::avx2>, xsimd::sse2>;
#else
using tier_archs = xsimd::arch_list<xsimd::default_arch>;
#endif

// The makeplan of the widest tier this CPU runs, picked on the first call.
// xsimd::dispatch reads CPUID, and on x86 also XCR0, which tells if the OS saves the AVX
// registers.
template<typename T>
int makeplan(int type, int dim, ci64 *n_modes, int iflag, int ntrans, T tol,
             finufft::plan_base<T> **pp, const finufft_opts *opts) {
  static const finufft::makeplan_fn<T> tier =
      xsimd::dispatch<tier_archs>(finufft::tier_entry<T>{})();
  return tier(type, dim, n_modes, iflag, ntrans, tol, pp, opts);
}
} // namespace

void finufft_default_opts(finufft_opts *o) { finufft_default_opts_t(o); }
void finufftf_default_opts(finufft_opts *o) { finufft_default_opts_t(o); }

int finufft_makeplan(int type, int dim, ci64 *n_modes, int iflag, int ntrans, f64 tol,
                     finufft_plan *pp, const finufft_opts *opts) {
  return safe_finufft_call([&]() -> int {
    finufft::plan_base<f64> *p = nullptr;
    *pp                        = nullptr;
    const int ier = makeplan<f64>(type, dim, n_modes, iflag, ntrans, tol, &p, opts);
    *pp = reinterpret_cast<finufft_plan>(p);
    return ier;
  });
}
int finufftf_makeplan(int type, int dim, ci64 *n_modes, int iflag, int ntrans, f32 tol,
                      finufftf_plan *pp, const finufft_opts *opts) {
  return safe_finufft_call([&]() -> int {
    finufft::plan_base<f32> *p = nullptr;
    *pp                        = nullptr;
    const int ier = makeplan<f32>(type, dim, n_modes, iflag, ntrans, tol, &p, opts);
    *pp = reinterpret_cast<finufftf_plan>(p);
    return ier;
  });
}

int finufft_setpts(finufft_plan p, i64 nj, cf64 *xj, cf64 *yj, cf64 *zj, i64 nk, cf64 *s,
                   cf64 *t, cf64 *u) {
  return safe_finufft_call([&]() -> int {
    return reinterpret_cast<finufft::plan_base<f64> *>(p)->setpts(nj, xj, yj, zj, nk, s,
                                                                  t, u);
  });
}
int finufftf_setpts(finufftf_plan p, i64 nj, cf32 *xj, cf32 *yj, cf32 *zj, i64 nk,
                    cf32 *s, cf32 *t, cf32 *u) {
  return safe_finufft_call([&]() -> int {
    return reinterpret_cast<finufft::plan_base<f32> *>(p)->setpts(nj, xj, yj, zj, nk, s,
                                                                  t, u);
  });
}

int finufft_execute(finufft_plan p, c128 *cj, c128 *fk) {
  return safe_finufft_call([&]() -> int {
    return reinterpret_cast<finufft::plan_base<f64> *>(p)->execute(cj, fk);
  });
}
int finufftf_execute(finufftf_plan p, c64 *cj, c64 *fk) {
  return safe_finufft_call([&]() -> int {
    return reinterpret_cast<finufft::plan_base<f32> *>(p)->execute(cj, fk);
  });
}
int finufft_execute_adjoint(finufft_plan p, c128 *cj, c128 *fk) {
  return safe_finufft_call([&]() -> int {
    return reinterpret_cast<finufft::plan_base<f64> *>(p)->execute_adjoint(cj, fk);
  });
}
int finufftf_execute_adjoint(finufftf_plan p, c64 *cj, c64 *fk) {
  return safe_finufft_call([&]() -> int {
    return reinterpret_cast<finufft::plan_base<f32> *>(p)->execute_adjoint(cj, fk);
  });
}

int finufft_destroy(finufft_plan p)
// Free everything we allocated inside of finufft_plan pointed to by p.
// Also must not crash if called immediately after finufft_makeplan.
// Thus either each thing free'd here is guaranteed to be nullptr or correctly
// allocated.
{
  return safe_finufft_call([&]() -> int {
    if (!p) // nullptr ptr, so not a ptr to a plan, report error
      return 1;

    delete reinterpret_cast<finufft::plan_base<f64> *>(p);
    return 0; // success
  });
}
int finufftf_destroy(finufftf_plan p)
// Free everything we allocated inside of finufft_plan pointed to by p.
// Also must not crash if called immediately after finufft_makeplan.
// Thus either each thing free'd here is guaranteed to be nullptr or correctly
// allocated.
{
  return safe_finufft_call([&]() -> int {
    if (!p) // nullptr ptr, so not a ptr to a plan, report error
      return 1;

    delete reinterpret_cast<finufft::plan_base<f32> *>(p);
    return 0; // success
  });
}
// Helper layer ...........................................................

namespace { // helpers local to this TU
template<typename T>
int guru(int n_dims, int type, int n_transf, i64 nj, const std::array<const T *, 3> &xyz,
         std::complex<T> *cj, int iflag, T eps, const std::array<ci64, 3> &n_modes,
         i64 nk, const std::array<const T *, 3> &stu, std::complex<T> *fk,
         const finufft_opts *popts)
// Helper layer between simple interfaces (with opts) and the guru functions.
// Errors throw finufft::exception and are caught by safe_finufft_call.
// Author: Andrea Malleo, 2019.
{
  return safe_finufft_call([&]() -> int {
    finufft::plan_base<T> *p = nullptr;
    makeplan<T>(type, n_dims, n_modes.data(), iflag, n_transf, eps, &p, popts);
    const std::unique_ptr<finufft::plan_base<T>> plan(p);
    plan->setpts(nj, xyz[0], xyz[1], xyz[2], nk, stu[0], stu[1], stu[2]);
    plan->execute(cj, fk);
    return 0;
  });
}
template<typename T>
int guru13(int n_dims, int type, int n_transf, i64 nj,
           const std::array<const T *, 3> &xyz, const std::complex<T> *cj, int iflag,
           T eps, const std::array<ci64, 3> &n_modes, i64 nk,
           const std::array<const T *, 3> &stu, std::complex<T> *fk,
           const finufft_opts *popts) {
  return guru(n_dims, type, n_transf, nj, xyz, const_cast<std::complex<T> *>(cj), iflag,
              eps, n_modes, nk, stu, fk, popts);
}
template<typename T>
int guru2(int n_dims, int type, int n_transf, i64 nj, const std::array<const T *, 3> &xyz,
          std::complex<T> *cj, int iflag, T eps, const std::array<ci64, 3> &n_modes,
          i64 nk, const std::array<const T *, 3> &stu, const std::complex<T> *fk,
          const finufft_opts *popts) {
  return guru(n_dims, type, n_transf, nj, xyz, cj, iflag, eps, n_modes, nk, stu,
              const_cast<std::complex<T> *>(fk), popts);
}
} // anonymous namespace

// Dimension 1111111111111111111111111111111111111111111111111111111111111111

int finufft1d1many(int n_transf, i64 nj, cf64 *xj, cc128 *cj, int iflag, f64 eps, i64 ms,
                   c128 *fk, const finufft_opts *opts) {
  return guru13<f64>(1, 1, n_transf, nj, {xj}, cj, iflag, eps, {ms, 1, 1}, 0, {}, fk,
                     opts);
}
int finufftf1d1many(int n_transf, i64 nj, cf32 *xj, cc64 *cj, int iflag, f32 eps, i64 ms,
                    c64 *fk, const finufft_opts *opts) {
  return guru13<f32>(1, 1, n_transf, nj, {xj}, cj, iflag, eps, {ms, 1, 1}, 0, {}, fk,
                     opts);
}

int finufft1d1(i64 nj, cf64 *xj, cc128 *cj, int iflag, f64 eps, i64 ms, c128 *fk,
               const finufft_opts *opts) {
  return finufft1d1many(1, nj, xj, cj, iflag, eps, ms, fk, opts);
}
int finufftf1d1(i64 nj, cf32 *xj, cc64 *cj, int iflag, f32 eps, i64 ms, c64 *fk,
                const finufft_opts *opts) {
  return finufftf1d1many(1, nj, xj, cj, iflag, eps, ms, fk, opts);
}

int finufft1d2many(int n_transf, i64 nj, cf64 *xj, c128 *cj, int iflag, f64 eps, i64 ms,
                   cc128 *fk, const finufft_opts *opts) {
  return guru2<f64>(1, 2, n_transf, nj, {xj}, cj, iflag, eps, {ms, 1, 1}, 0, {}, fk,
                    opts);
}
int finufftf1d2many(int n_transf, i64 nj, cf32 *xj, c64 *cj, int iflag, f32 eps, i64 ms,
                    cc64 *fk, const finufft_opts *opts) {
  return guru2<f32>(1, 2, n_transf, nj, {xj}, cj, iflag, eps, {ms, 1, 1}, 0, {}, fk,
                    opts);
}

int finufft1d2(i64 nj, cf64 *xj, c128 *cj, int iflag, f64 eps, i64 ms, cc128 *fk,
               const finufft_opts *opts) {
  return finufft1d2many(1, nj, xj, cj, iflag, eps, ms, fk, opts);
}
int finufftf1d2(i64 nj, cf32 *xj, c64 *cj, int iflag, f32 eps, i64 ms, cc64 *fk,
                const finufft_opts *opts) {
  return finufftf1d2many(1, nj, xj, cj, iflag, eps, ms, fk, opts);
}

int finufft1d3many(int n_transf, i64 nj, cf64 *xj, cc128 *cj, int iflag, f64 eps, i64 nk,
                   cf64 *s, c128 *fk, const finufft_opts *opts) {
  return guru13<f64>(1, 3, n_transf, nj, {xj}, cj, iflag, eps, {0, 0, 0}, nk, {s}, fk,
                     opts);
}
int finufftf1d3many(int n_transf, i64 nj, cf32 *xj, cc64 *cj, int iflag, f32 eps, i64 nk,
                    cf32 *s, c64 *fk, const finufft_opts *opts) {
  return guru13<f32>(1, 3, n_transf, nj, {xj}, cj, iflag, eps, {0, 0, 0}, nk, {s}, fk,
                     opts);
}
int finufft1d3(i64 nj, cf64 *xj, cc128 *cj, int iflag, f64 eps, i64 nk, cf64 *s, c128 *fk,
               const finufft_opts *opts) {
  return finufft1d3many(1, nj, xj, cj, iflag, eps, nk, s, fk, opts);
}
int finufftf1d3(i64 nj, cf32 *xj, cc64 *cj, int iflag, f32 eps, i64 nk, cf32 *s, c64 *fk,
                const finufft_opts *opts) {
  return finufftf1d3many(1, nj, xj, cj, iflag, eps, nk, s, fk, opts);
}

// Dimension 22222222222222222222222222222222222222222222222222222222222222222

int finufft2d1many(int n_transf, i64 nj, cf64 *xj, cf64 *yj, cc128 *c, int iflag, f64 eps,
                   i64 ms, i64 mt, c128 *fk, const finufft_opts *opts) {
  return guru13<f64>(2, 1, n_transf, nj, {xj, yj}, c, iflag, eps, {ms, mt, 1}, 0, {}, fk,
                     opts);
}
int finufftf2d1many(int n_transf, i64 nj, cf32 *xj, cf32 *yj, cc64 *c, int iflag, f32 eps,
                    i64 ms, i64 mt, c64 *fk, const finufft_opts *opts) {
  return guru13<f32>(2, 1, n_transf, nj, {xj, yj}, c, iflag, eps, {ms, mt, 1}, 0, {}, fk,
                     opts);
}
int finufft2d1(i64 nj, cf64 *xj, cf64 *yj, cc128 *cj, int iflag, f64 eps, i64 ms, i64 mt,
               c128 *fk, const finufft_opts *opts) {
  return finufft2d1many(1, nj, xj, yj, cj, iflag, eps, ms, mt, fk, opts);
}
int finufftf2d1(i64 nj, cf32 *xj, cf32 *yj, cc64 *cj, int iflag, f32 eps, i64 ms, i64 mt,
                c64 *fk, const finufft_opts *opts) {
  return finufftf2d1many(1, nj, xj, yj, cj, iflag, eps, ms, mt, fk, opts);
}

int finufft2d2many(int n_transf, i64 nj, cf64 *xj, cf64 *yj, c128 *c, int iflag, f64 eps,
                   i64 ms, i64 mt, cc128 *fk, const finufft_opts *opts) {
  return guru2<f64>(2, 2, n_transf, nj, {xj, yj}, c, iflag, eps, {ms, mt, 1}, 0, {}, fk,
                    opts);
}
int finufftf2d2many(int n_transf, i64 nj, cf32 *xj, cf32 *yj, c64 *c, int iflag, f32 eps,
                    i64 ms, i64 mt, cc64 *fk, const finufft_opts *opts) {
  return guru2<f32>(2, 2, n_transf, nj, {xj, yj}, c, iflag, eps, {ms, mt, 1}, 0, {}, fk,
                    opts);
}
int finufft2d2(i64 nj, cf64 *xj, cf64 *yj, c128 *cj, int iflag, f64 eps, i64 ms, i64 mt,
               cc128 *fk, const finufft_opts *opts) {
  return finufft2d2many(1, nj, xj, yj, cj, iflag, eps, ms, mt, fk, opts);
}
int finufftf2d2(i64 nj, cf32 *xj, cf32 *yj, c64 *cj, int iflag, f32 eps, i64 ms, i64 mt,
                cc64 *fk, const finufft_opts *opts) {
  return finufftf2d2many(1, nj, xj, yj, cj, iflag, eps, ms, mt, fk, opts);
}

int finufft2d3many(int n_transf, i64 nj, cf64 *xj, cf64 *yj, cc128 *cj, int iflag,
                   f64 eps, i64 nk, cf64 *s, cf64 *t, c128 *fk,
                   const finufft_opts *opts) {
  return guru13<f64>(2, 3, n_transf, nj, {xj, yj}, cj, iflag, eps, {0, 0, 0}, nk, {s, t},
                     fk, opts);
}
int finufftf2d3many(int n_transf, i64 nj, cf32 *xj, cf32 *yj, cc64 *cj, int iflag,
                    f32 eps, i64 nk, cf32 *s, cf32 *t, c64 *fk,
                    const finufft_opts *opts) {
  return guru13<f32>(2, 3, n_transf, nj, {xj, yj}, cj, iflag, eps, {0, 0, 0}, nk, {s, t},
                     fk, opts);
}
int finufft2d3(i64 nj, cf64 *xj, cf64 *yj, cc128 *cj, int iflag, f64 eps, i64 nk, cf64 *s,
               cf64 *t, c128 *fk, const finufft_opts *opts) {
  return finufft2d3many(1, nj, xj, yj, cj, iflag, eps, nk, s, t, fk, opts);
}
int finufftf2d3(i64 nj, cf32 *xj, cf32 *yj, cc64 *cj, int iflag, f32 eps, i64 nk, cf32 *s,
                cf32 *t, c64 *fk, const finufft_opts *opts) {
  return finufftf2d3many(1, nj, xj, yj, cj, iflag, eps, nk, s, t, fk, opts);
}

// Dimension 3333333333333333333333333333333333333333333333333333333333333333

int finufft3d1many(int n_transf, i64 nj, cf64 *xj, cf64 *yj, cf64 *zj, cc128 *cj,
                   int iflag, f64 eps, i64 ms, i64 mt, i64 mu, c128 *fk,
                   const finufft_opts *opts) {
  return guru13<f64>(3, 1, n_transf, nj, {xj, yj, zj}, cj, iflag, eps, {ms, mt, mu}, 0,
                     {}, fk, opts);
}
int finufftf3d1many(int n_transf, i64 nj, cf32 *xj, cf32 *yj, cf32 *zj, cc64 *cj,
                    int iflag, f32 eps, i64 ms, i64 mt, i64 mu, c64 *fk,
                    const finufft_opts *opts) {
  return guru13<f32>(3, 1, n_transf, nj, {xj, yj, zj}, cj, iflag, eps, {ms, mt, mu}, 0,
                     {}, fk, opts);
}
int finufft3d1(i64 nj, cf64 *xj, cf64 *yj, cf64 *zj, cc128 *cj, int iflag, f64 eps,
               i64 ms, i64 mt, i64 mu, c128 *fk, const finufft_opts *opts) {
  return finufft3d1many(1, nj, xj, yj, zj, cj, iflag, eps, ms, mt, mu, fk, opts);
}
int finufftf3d1(i64 nj, cf32 *xj, cf32 *yj, cf32 *zj, cc64 *cj, int iflag, f32 eps,
                i64 ms, i64 mt, i64 mu, c64 *fk, const finufft_opts *opts) {
  return finufftf3d1many(1, nj, xj, yj, zj, cj, iflag, eps, ms, mt, mu, fk, opts);
}

int finufft3d2many(int n_transf, i64 nj, cf64 *xj, cf64 *yj, cf64 *zj, c128 *cj,
                   int iflag, f64 eps, i64 ms, i64 mt, i64 mu, cc128 *fk,
                   const finufft_opts *opts) {
  return guru2<f64>(3, 2, n_transf, nj, {xj, yj, zj}, cj, iflag, eps, {ms, mt, mu}, 0, {},
                    fk, opts);
}
int finufftf3d2many(int n_transf, i64 nj, cf32 *xj, cf32 *yj, cf32 *zj, c64 *cj,
                    int iflag, f32 eps, i64 ms, i64 mt, i64 mu, cc64 *fk,
                    const finufft_opts *opts) {
  return guru2<f32>(3, 2, n_transf, nj, {xj, yj, zj}, cj, iflag, eps, {ms, mt, mu}, 0, {},
                    fk, opts);
}
int finufft3d2(i64 nj, cf64 *xj, cf64 *yj, cf64 *zj, c128 *cj, int iflag, f64 eps, i64 ms,
               i64 mt, i64 mu, cc128 *fk, const finufft_opts *opts) {
  return finufft3d2many(1, nj, xj, yj, zj, cj, iflag, eps, ms, mt, mu, fk, opts);
}
int finufftf3d2(i64 nj, cf32 *xj, cf32 *yj, cf32 *zj, c64 *cj, int iflag, f32 eps, i64 ms,
                i64 mt, i64 mu, cc64 *fk, const finufft_opts *opts) {
  return finufftf3d2many(1, nj, xj, yj, zj, cj, iflag, eps, ms, mt, mu, fk, opts);
}

int finufft3d3many(int n_transf, i64 nj, cf64 *xj, cf64 *yj, cf64 *zj, cc128 *cj,
                   int iflag, f64 eps, i64 nk, cf64 *s, cf64 *t, cf64 *u, c128 *fk,
                   const finufft_opts *opts) {
  return guru13<f64>(3, 3, n_transf, nj, {xj, yj, zj}, cj, iflag, eps, {0, 0, 0}, nk,
                     {s, t, u}, fk, opts);
}
int finufftf3d3many(int n_transf, i64 nj, cf32 *xj, cf32 *yj, cf32 *zj, cc64 *cj,
                    int iflag, f32 eps, i64 nk, cf32 *s, cf32 *t, cf32 *u, c64 *fk,
                    const finufft_opts *opts) {
  return guru13<f32>(3, 3, n_transf, nj, {xj, yj, zj}, cj, iflag, eps, {0, 0, 0}, nk,
                     {s, t, u}, fk, opts);
}
int finufft3d3(i64 nj, cf64 *xj, cf64 *yj, cf64 *zj, cc128 *cj, int iflag, f64 eps,
               i64 nk, cf64 *s, cf64 *t, cf64 *u, c128 *fk, const finufft_opts *opts) {
  return finufft3d3many(1, nj, xj, yj, zj, cj, iflag, eps, nk, s, t, u, fk, opts);
}
int finufftf3d3(i64 nj, cf32 *xj, cf32 *yj, cf32 *zj, cc64 *cj, int iflag, f32 eps,
                i64 nk, cf32 *s, cf32 *t, cf32 *u, c64 *fk, const finufft_opts *opts) {
  return finufftf3d3many(1, nj, xj, yj, zj, cj, iflag, eps, nk, s, t, u, fk, opts);
}
