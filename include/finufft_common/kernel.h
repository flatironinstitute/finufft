#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <type_traits>
#include <vector>

#include <finufft_common/constants.h>
#include <finufft_common/pswf.h>
#include <finufft_common/spread_opts.h>
#include <finufft_common/utils.h>
#include <finufft_errors.h>

namespace finufft::kernel {

template<class T, class F> std::vector<T> poly_fit(F &&f, int n) {
  static_assert(std::is_floating_point_v<T>, "T must be floating-point");
  /* Expects f, a function handle for arguments on [-1,1], both I/O type T.
     Returns vector of n coefficients a_{n-1}, ... a_1, a_0 of degree-(n-1)
     polynomial that interpolates f at a set of hard-wired Chebyshev nodes.

     Barbone, Fall 2025.
     Barnett 12/29/25-1/13/26 removed a,b to simplify; no poly defn confusion.
  */

  // 1) Type-1 Chebyshev nodes t_k, data samples y_k = f(t_k)
  std::vector<T> t(n), y(n);
  for (int k = 0; k < n; ++k) {
    t[k] = std::cos((T(2 * k + 1) * common::PI) / (T(2) * T(n))); // in (-1,1)
    // t[k]       = std::cos((T(k) * common::PI) / T(n-1)); // type-2 in [-1,1] also ok
    y[k] = static_cast<T>(f(t[k])); // evaluate this sample
  }

  // 2) Newton divided differences on t: coef[j] = f[t0,..,tj]
  std::vector<T> coef = y;
  for (int j = 1; j < n; ++j)
    for (int i = n - 1; i >= j; --i)
      coef[i] = (coef[i] - coef[i - 1]) / (t[i] - t[i - j]);

  // 3) Convert Newton form to monomial coeffs in t (low→high)
  // Multiply a polynomial p(t) by (t - c).
  // Input p holds coefficients low->high (p[0] + p[1] t + p[2] t^2 + ...).
  // Returns r of length p.size()+1 so that r represents (t - c)*p(t).
  // Concretely: r[i] = -c*p[i] + (i>0 ? p[i-1] : 0) for i=0..p.size()-1,
  // and r[p.size()] = p[p.size()-1].
  auto mul_by_linear = [](const std::vector<T> &p, T c) {
    std::vector<T> r(p.size() + 1, T(0));
    for (std::size_t i = 0; i < p.size(); ++i) {
      r[i] += -c * p[i]; // (t - c)*p
      r[i + 1] += p[i];
    }
    return r;
  };

  std::vector<T> c(n, T(0));  // output coefficients in t
  std::vector<T> basis{T(1)}; // Π_{m<j} (t - t_m), low→high
  c[0] += coef[0];
  for (int j = 1; j < n; ++j) {
    basis = mul_by_linear(basis, t[j - 1]);
    for (std::size_t m = 0; m < basis.size(); ++m) c[m] += coef[j] * basis[m];
  }
  std::reverse(c.begin(), c.end()); // convert to Horner ordering (high -> low)
  return c;
}

// min and max number of poly coeffs allowed (compiled) for a given spread width ns.
// Since for low upsampfacs, ns=16 can need only nc~12, allow such low nc here.
// Note: spreadinterp.cpp compilation time grows with the gap between these bounds...
inline constexpr int min_nc_given_ns(int ns) {
  return std::max(common::MIN_NC, ns - 4); // note must stay in bounds from constants.h
}
inline constexpr int max_nc_given_ns(int ns) { return std::min(common::MAX_NC, ns + 3); }

// The spread/interp kernel phi_beta(z) on z in [-1,1]. Not performance-critical;
// used only for polynomial interpolation (precompute_horner_coeffs). Always double.
// Defined in src/common/kernel.cpp.
std::function<double(double)> kernel_definition_lambda(const finufft_spread_opts &spopts);

int theoretical_kernel_ns(double tol, int dim, int type, double sigma);

double min_sigma_for_aliasing_error(double tol, int dim, int type, int ns);

double min_sigma_for_deconv_error(double tol, int dim, int ns, double eps_mach);

template<class T>
FINUFFT_HOST_DEVICE inline T evaluate_kernel_horner(T x, int ns, int nc, const T *coeffs,
                                                    std::size_t stride)
/* Scalar evaluation of the piecewise-polynomial kernel approximant at x, in grid
   units, support [-ns/2,ns/2]. Returns phi(2x/ns). Need not be fast.
   Inputs: ns = kernel width, nc = # coeffs per panel, coeffs[j*stride+i] = j'th
   Horner coeff (j=0 highest degree) of panel i, as made by fit_horner_coeffs.
   Used by CPU evaluate_kernel_runtime. In CUDA builds, also host and device code.
   Moved from CPU evaluate_kernel_runtime, Barbone 12/26.
*/
{
  const T ns2       = ns / T(2.0);          // half width w/2, in grid point units
  const bool inside = x > -ns2 && x <= ns2; // x lies in the support
  int i             = 0;                    // panel index: # of interior edges below x
  for (int k = 1; k < ns; ++k) i += x > -ns2 + T(k); // no break, so no divergent branch
  const T z = std::fma(T(2.0), x - T(i), T(ns - 1)); // maps panel to z in [-1,1]
  T res     = T(0.0);
  for (int j = 0; j < nc; ++j) // Horner loop (highest to lowest order)...
    res = std::fma(res, z, coeffs[j * stride + i]);
  return inside ? res : T(0.0);
}

template<class T>
int fit_horner_coeffs(const finufft_spread_opts &spopts, int nc_fit, std::size_t stride,
                      double tol_cutoff, T *out)
/* Solve for piecewise Horner coeffs for the kernel selected by spopts: one
   polynomial of degree nc_fit-1 on each of the nspread panels of its support.
   Inputs:
     spopts     - kernel choice (kerformula, beta) and width nspread.
     nc_fit     - # coeffs to fit per panel, at most max_nc_given_ns(nspread).
     stride     - row length of out, >= nspread (CPU pads for SIMD, GPU does not).
     tol_cutoff - leading coeffs below this on all panels are dropped. 0 keeps all
                  nc_fit coeffs.
   Output:
     out        - out[k*stride+j] = k'th coeff (k=0 highest degree) of panel j.
                  Zeroed by this function first, so padding columns stay zero.
   Returns nc, the # coeffs per panel to evaluate, in [min_nc_given_ns, nc_fit].
   Used by CPU precompute_horner_coeffs and GPU precompute_horner_coeffs.
   Marco Barbone, Fall 2025. Barnett & Lu edits and two bugs fixed, Jan 2026.
   Moved from CPU precompute_horner_coeffs, to share with GPU, Barbone 12/26.
*/
{
  const int nspread        = spopts.nspread;
  const auto kernel_lambda = kernel_definition_lambda(spopts);
  int nc                   = common::MIN_NC; // will become the number of coeffs used
  std::fill_n(out, std::size_t(nc_fit) * stride, T(0)); // rows are adjacent in memory

  // First pass: fit at max_degree (nc_fit-1), and save these coeffs,
  // then determine largest nc needed and shuffle the coeffs if nc<nc_fit.
  // Note: `poly_fit()` returns coefficients in descending-degree order
  // (highest-degree first): coeffs[0] is the highest-degree term.
  for (int j = 0; j < nspread; ++j) { // ......... loop over intervals (panels)
    // affine map of x in [-1,1] to z in jth interval [-1+2j/w,-1+2(j+1)/w]
    const T xshiftj                 = T(2 * j + 1 - nspread); // jth center in [-w,w]
    // *** explore making this lambda double always, like kernel itself:
    const auto kernel_this_interval = [xshiftj, nspread, kernel_lambda](T x) -> T {
      const T z = (x + xshiftj) / (T)nspread;
      return (T)kernel_lambda((double)z);
    };

    // we're fitting in float for T=float, *** explore always double:
    const auto coeffs = poly_fit<T>(kernel_this_interval, nc_fit);

    // Save coefficients directly into final table (transposed/padded):
    // coeffs[k] is highest->lowest, store at row k for panel j.
    for (size_t k = 0; k < coeffs.size(); ++k) out[k * stride + j] = coeffs[k];

    // Truncate polynomial degree using a numerical coeff size cut-off:
    // truncation at nc is allowed if all coeffs of degree nc have magnitude
    // less than tol_cutoff. The smallest such nc is found.
    // Note: ordering is coeffs[0] highest degree, to coeffs[nc_fit-1] const term.
    int nc_needed = 0; // initialize. then step down from highest degree...
    for (size_t k = 0; k < coeffs.size(); ++k) { // power is nc_fit-1-k
      if (std::abs(coeffs[k]) >= tol_cutoff) {   // stop when large enough
        nc_needed = static_cast<int>(coeffs.size() - k);
        break;
      }
    }
    if (nc_needed > nc) nc = nc_needed; // nc update to be max over panels j
  } // .............. end loop

  // nc = nc_fit;  // overrides truncation, useful for debugging
  //     prevent nc falling off bottom of valid range...
  nc = std::max(nc, min_nc_given_ns(nspread));
  // (we know nc cannot be larger than valid due to nc_fit initialization above)

  // If the max required degree (nc) is less than nc_fit, we must shift
  // the coefficients "left" (to lower row indices) so that the significant
  // coefficients end at row nc-1.
  if (nc < nc_fit) {
    const size_t shift = nc_fit - nc;
    for (size_t k = 0; k < static_cast<size_t>(nc); ++k)
      for (size_t j = 0; j < stride; ++j)
        out[k * stride + j] = out[(k + shift) * stride + j];
    // Zero out the now-unused tail rows for cleanliness
    for (size_t k = nc; k < static_cast<size_t>(nc_fit); ++k)
      for (size_t j = 0; j < stride; ++j) out[k * stride + j] = T(0);
  }
  return nc;
}

// Clamp a theoretical kernel width to the width the plan will actually use: clip to
// [MIN_NSPREAD, MAX_NSPREAD] (widest spreadinterp template compiled),
// then the float catastrophic-cancellation guard. Shared by setup_spreadinterp() and
// the upsampfac heuristic so they agree on the width.
int clamp_kernel_ns(int ns, double upsampfac, int dim, bool is_float);

void set_kernel_shape_given_ns(finufft_spread_opts &opts, int debug);

// Sets spopts.nspread and the kernel shape for tol, dim, type and spopts.upsampfac.
// The result is the width before clamp_kernel_ns(). The caller warns on narrowing.
template<class T>
inline int set_kernel_ns_given_tol(finufft_spread_opts &spopts, double tol, int dim,
                                   int type, int debug) {
  const int ns_theory = theoretical_kernel_ns(tol, dim, type, spopts.upsampfac);
  spopts.nspread =
      clamp_kernel_ns(ns_theory, spopts.upsampfac, dim, std::is_same_v<T, float>);
  set_kernel_shape_given_ns(spopts, debug);
  return ns_theory;
}

// Analytic PSWF self-FT parameters. The order-0 PSWF is an eigenfunction of the
// finite Fourier transform, so the kernel's continuous FT is a rescaled copy of the
// kernel itself: phihat(xi) = prefac * phi(grid_scale*xi), with phi the Horner
// approximant (evaluate_kernel_runtime, grid-unit arg), grid_scale = J2^2/beta,
// J2 = nspread/2, and prefac = phihat(0) = int phi dx (as phi(0)=1). That integral
// is closed-form from the panel coeffs: on panel i, phi = sum_j coeffs[j*stride+i]
// z^(nc-1-j), z in [-1,1], dz = 2dx, so odd powers cancel and the whole setup is
// ~ns.nc/2 flops, no quadrature. Integrating the approximant rather than the exact
// PSWF makes phihat the FT of the function actually spread. Valid only inside the
// kernel support, |xi| <= 1/grid_scale = 2.beta/nspread; type-3 deconv evaluates at
// |xi| <= pi/upsampfac (= h.gam.S, setpts), and over every reachable (tol, dim,
// precision, upsampfac >= 1.1) the margin 2.beta/nspread - pi/upsampfac is >= 0.47
// for kerformula 7-9. Returns (grid_scale, prefac). Used by the type-3 per-target
// evaluator (Kernel_onedim_FT); type-1/2 fseries keeps quadrature. GPU-reusable.
// Barbone 7/23/26.
template<class TF>
inline std::tuple<double, double> pswf_selfft_params(
    int nspread, double beta, const TF *coeffs, int nc, int stride) {
  double prefac = 0;
  for (int i = 0; i < nspread; ++i)
    for (int j = nc - 1; j >= 0; j -= 2) // even powers of z only
      prefac += double(coeffs[j * stride + i]) / (nc - j);
  const double J2 = nspread / 2.0; // half-width of kernel z-support
  return {J2 * J2 / beta, prefac};
}

template<int NS, int NC> inline constexpr bool ValidKernelParams() noexcept {
  // NS = nspread (kernel width), NC = # poly coeffs in Horner evaluator.
  // Defines the compiled range of NC for each NS, in spreadinterp.
  // Other instantiations can be
  // compiled away at call sites using if constexpr to reduce binary size.
  // Barbone Dec 2025.
  // AHB changed to use the above two expressions, but needs checking if compile-time ok
  return (NC >= min_nc_given_ns(NS)) && (NC <= max_nc_given_ns(NS));
}

} // namespace finufft::kernel

namespace finufft::common {

// These are documented at their source code in kernel.cpp:

BIGINT fine_grid_len(double sigma, double n_modes, int ns);
std::tuple<BIGINT, double, double> nhg_type3(double sigma, double X, double S, int ns,
                                             BIGINT max_nf);
double rounding_error(double eps_mach, double mode_diagonal);

} // namespace finufft::common
