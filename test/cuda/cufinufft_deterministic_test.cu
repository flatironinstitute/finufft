// Tests for opt-in deterministic Type-1/Type-3 spreading (opts.gpu_deterministic)
// and double-word (float-float) fast paths on low-FP64 GPUs.

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/complex.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <cufinufft.h>
#include <cufinufft/dw_math.hpp>
#include <cufinufft/fixedpoint.hpp>
#include <cufinufft/spreadinterp.hpp>
#include <cufinufft/types.hpp>
#include <finufft_common/constants.h>
#include <finufft_errors.h>

#include "../utils/dirft1d.hpp"
#include "../utils/dirft2d.hpp"
#include "../utils/dirft3d.hpp"

using ::finufft::common::PI;

namespace {

template<typename T>
using cuplan =
    std::conditional_t<std::is_same_v<T, float>, cufinufftf_plan, cufinufft_plan>;

template<typename T>
int api_makeplan(int type, int dim, const int64_t *nmodes, int iflag, int ntransf, T tol,
                 cuplan<T> *plan, const cufinufft_opts *opts) {
  if constexpr (std::is_same_v<T, float>)
    return cufinufftf_makeplan(type, dim, nmodes, iflag, ntransf, tol, plan, opts);
  else
    return cufinufft_makeplan(type, dim, nmodes, iflag, ntransf, tol, plan, opts);
}

template<typename T>
int api_setpts(cuplan<T> plan, int64_t M, const T *x, const T *y, const T *z, int N,
               const T *s, const T *t, const T *u) {
  if constexpr (std::is_same_v<T, float>)
    return cufinufftf_setpts(plan, M, x, y, z, N, s, t, u);
  else
    return cufinufft_setpts(plan, M, x, y, z, N, s, t, u);
}

template<typename T>
int api_execute(cuplan<T> plan, cuda_complex<T> *c, cuda_complex<T> *fk) {
  if constexpr (std::is_same_v<T, float>)
    return cufinufftf_execute(plan, c, fk);
  else
    return cufinufft_execute(plan, c, fk);
}

template<typename T> int api_destroy(cuplan<T> plan) {
  if constexpr (std::is_same_v<T, float>)
    return cufinufftf_destroy(plan);
  else
    return cufinufft_destroy(plan);
}

template<typename T>
bool bitwise_equal(const std::vector<thrust::complex<T>> &a,
                   const std::vector<thrust::complex<T>> &b) {
  if (a.size() != b.size()) return false;
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(thrust::complex<T>)) == 0;
}

// Relative L2 error of (got / got_scale) against ref.
template<typename T>
double scaled_rel_l2(const std::vector<thrust::complex<T>> &ref,
                     const std::vector<thrust::complex<T>> &got, double got_scale = 1.0) {
  assert(ref.size() == got.size());
  double err2 = 0.0;
  double nrm2 = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double rr = static_cast<double>(ref[i].real());
    const double ri = static_cast<double>(ref[i].imag());
    const double gr = static_cast<double>(got[i].real()) / got_scale;
    const double gi = static_cast<double>(got[i].imag()) / got_scale;
    const double dr = rr - gr;
    const double di = ri - gi;
    err2 += dr * dr + di * di;
    nrm2 += rr * rr + ri * ri;
  }
  return std::sqrt(err2 / nrm2);
}

// Helper to run one Type-1, Type-2, or Type-3 transform via the public C API.
// Returns the makeplan error code if makeplan fails, otherwise 0.
template<typename T>
int run_cufinufft(int type, int dim, const int64_t nmodes[3], int iflag, int ntransf,
                  T tol, const cufinufft_opts &opts, const std::vector<T> &x,
                  const std::vector<T> &y, const std::vector<T> &z,
                  const std::vector<T> &s, const std::vector<T> &t,
                  const std::vector<T> &u, const std::vector<thrust::complex<T>> &in,
                  std::vector<thrust::complex<T>> &out) {
  const int64_t M = static_cast<int64_t>(x.size());
  const int N     = (type == 3) ? static_cast<int>(s.size()) : 0;

  cuplan<T> plan  = nullptr;
  const int ier   = api_makeplan<T>(type, dim, nmodes, iflag, ntransf, tol, &plan, &opts);
  if (ier != 0) return ier;

  thrust::device_vector<T> dx(x.begin(), x.end());
  thrust::device_vector<T> dy(y.begin(), y.end());
  thrust::device_vector<T> dz(z.begin(), z.end());
  thrust::device_vector<T> ds(s.begin(), s.end());
  thrust::device_vector<T> dt(t.begin(), t.end());
  thrust::device_vector<T> du(u.begin(), u.end());

  const T *dx_p = dx.empty() ? nullptr : thrust::raw_pointer_cast(dx.data());
  const T *dy_p =
      (dim >= 2 && !dy.empty()) ? thrust::raw_pointer_cast(dy.data()) : nullptr;
  const T *dz_p =
      (dim >= 3 && !dz.empty()) ? thrust::raw_pointer_cast(dz.data()) : nullptr;
  const T *ds_p =
      (type == 3 && !ds.empty()) ? thrust::raw_pointer_cast(ds.data()) : nullptr;
  const T *dt_p = (type == 3 && dim >= 2 && !dt.empty())
                      ? thrust::raw_pointer_cast(dt.data())
                      : nullptr;
  const T *du_p = (type == 3 && dim >= 3 && !du.empty())
                      ? thrust::raw_pointer_cast(du.data())
                      : nullptr;

  assert(api_setpts<T>(plan, M, dx_p, dy_p, dz_p, N, ds_p, dt_p, du_p) == 0);

  const std::size_t n_out = (type == 2)
                                ? static_cast<std::size_t>(M) * ntransf
                                : (type == 3 ? static_cast<std::size_t>(N) * ntransf
                                             : static_cast<std::size_t>(nmodes[0]) *
                                                   (dim >= 2 ? nmodes[1] : 1) *
                                                   (dim >= 3 ? nmodes[2] : 1) * ntransf);
  out.resize(n_out);

  thrust::device_vector<thrust::complex<T>> d_in(in.begin(), in.end());
  thrust::device_vector<thrust::complex<T>> d_out(n_out);

  auto *d_in_p =
      reinterpret_cast<cuda_complex<T> *>(thrust::raw_pointer_cast(d_in.data()));
  auto *d_out_p =
      reinterpret_cast<cuda_complex<T> *>(thrust::raw_pointer_cast(d_out.data()));

  if (type == 2) {
    assert(api_execute<T>(plan, d_out_p, d_in_p) == 0);
  } else {
    assert(api_execute<T>(plan, d_in_p, d_out_p) == 0);
  }
  assert(cudaDeviceSynchronize() == cudaSuccess);

  thrust::host_vector<thrust::complex<T>> h_out = d_out;
  out.assign(h_out.begin(), h_out.end());
  assert(api_destroy<T>(plan) == 0);
  return 0;
}

template<typename T>
void fill_random_points(int dim, int M, int N_t3, const int64_t nmodes[3], uint64_t seed,
                        std::vector<T> &x, std::vector<T> &y, std::vector<T> &z,
                        std::vector<T> &s, std::vector<T> &t, std::vector<T> &u,
                        std::vector<thrust::complex<T>> &c, bool clustered = false) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u11(-1.0, 1.0);
  x.resize(M);
  y.resize(dim >= 2 ? M : 0);
  z.resize(dim >= 3 ? M : 0);
  c.resize(M);
  const double coord_scale = clustered ? 0.25 * PI : 2.5 * PI;
  for (int i = 0; i < M; ++i) {
    x[i] = static_cast<T>(coord_scale * u11(rng));
    if (dim >= 2) y[i] = static_cast<T>(coord_scale * u11(rng));
    if (dim >= 3) z[i] = static_cast<T>(coord_scale * u11(rng));
    c[i] = thrust::complex<T>(static_cast<T>(u11(rng)), static_cast<T>(u11(rng)));
  }
  if (N_t3 > 0) {
    s.resize(N_t3);
    t.resize(dim >= 2 ? N_t3 : 0);
    u.resize(dim >= 3 ? N_t3 : 0);
    for (int k = 0; k < N_t3; ++k) {
      s[k] = static_cast<T>(0.5 * nmodes[0] * u11(rng) + 0.7);
      if (dim >= 2) t[k] = static_cast<T>(0.5 * nmodes[1] * u11(rng) - 0.3);
      if (dim >= 3) u[k] = static_cast<T>(0.5 * nmodes[2] * u11(rng) + 0.4);
    }
  } else {
    s.clear();
    t.clear();
    u.clear();
  }
}

// 1. Device-side unit test of dw_math.hpp Horner evaluation (runs on every GPU,
// including H100/A100 where the runtime DW fast path stays off).
template<int w>
__global__ void test_dw_horner_kernel(const double *xs, int n, double *max_err_out) {
  double local_max = 0.0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += blockDim.x * gridDim.x) {
    const double x = xs[i];
    double ref[w];
    cufinufft::dwmath::dw got[w];
    cufinufft::spreadinterp::eval_kernel_vec_horner<double, w>(ref, x, 2.0);
    cufinufft::dwmath::eval_kernel_vec_horner_dw<w>(got, x);
    for (int j = 0; j < w; ++j) {
      const double diff = std::fabs(cufinufft::dwmath::dw_to_double(got[j]) - ref[j]);
      if (diff > local_max) local_max = diff;
    }
  }
  // Single-block max reduction over 128 threads.
  __shared__ double smem[128];
  smem[threadIdx.x] = local_max;
  __syncthreads();
  for (unsigned int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s && smem[threadIdx.x + s] > smem[threadIdx.x])
      smem[threadIdx.x] = smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) *max_err_out = smem[0];
}

template<int w> void check_device_dw_horner() {
  const int n = 4096;
  std::vector<double> h_x(n);
  std::mt19937_64 rng(7000 + w);
  std::uniform_real_distribution<double> dist(-0.5 * w, -0.5 * w + 1.0);
  for (int i = 0; i < n; ++i) h_x[i] = dist(rng);
  h_x[0] = -0.5 * w;
  h_x[1] = -0.5 * w + 1.0;

  thrust::device_vector<double> d_x(h_x.begin(), h_x.end());
  thrust::device_vector<double> d_err(1, 0.0);
  test_dw_horner_kernel<w><<<1, 128>>>(thrust::raw_pointer_cast(d_x.data()), n,
                                       thrust::raw_pointer_cast(d_err.data()));
  assert(cudaDeviceSynchronize() == cudaSuccess);
  const double max_err = d_err[0];
  assert(std::isfinite(max_err) && max_err < 5e-14);
}

template<int W> void check_device_dw_horner_up_to() {
  check_device_dw_horner<W>();
  if constexpr (W < cufinufft::dwmath::DW_HORNER_MAX_NS) {
    check_device_dw_horner_up_to<W + 1>();
  }
}

void test_device_dw_math() { check_device_dw_horner_up_to<2>(); }

// 2. 5-run bit-exactness, Method 1 == Method 2, and gpu_sort=0 == gpu_sort=1
template<typename T> void test_bit_exactness_and_invariance(int dim, int type, T tol) {
  const int64_t nmodes[3] = {dim == 1 ? 64 : (dim == 2 ? 24 : 10),
                             dim >= 2 ? (dim == 2 ? 20 : 10) : 1, dim == 3 ? 10 : 1};
  const int M             = (dim == 3) ? 8000 : 16000;
  const int N_t3          = (type == 3) ? 64 : 0;

  std::vector<T> x, y, z, s, t, u;
  std::vector<thrust::complex<T>> c;
  // Cluster points to maximize atomic contention on shared grid cells.
  fill_random_points<T>(dim, M, N_t3, nmodes, 1000 + dim * 10 + type, x, y, z, s, t, u, c,
                        /*clustered=*/true);

  cufinufft_opts opts_auto;
  cufinufft_default_opts(&opts_auto);
  opts_auto.gpu_deterministic = 1;
  opts_auto.gpu_method        = 0;

  // 5 repeated runs must be bit-for-bit identical.
  std::vector<thrust::complex<T>> ref;
  assert(run_cufinufft<T>(type, dim, nmodes, 1, 1, tol, opts_auto, x, y, z, s, t, u, c,
                          ref) == 0);
  for (int r = 1; r < 5; ++r) {
    std::vector<thrust::complex<T>> got;
    assert(run_cufinufft<T>(type, dim, nmodes, 1, 1, tol, opts_auto, x, y, z, s, t, u, c,
                            got) == 0);
    assert(bitwise_equal(ref, got));
  }

  // Method 1 (sort=0) == Method 1 (sort=1) == Method 2 (if it fits in shmem) == auto.
  cufinufft_opts opts_m1_s0 = opts_auto;
  opts_m1_s0.gpu_method     = 1;
  opts_m1_s0.gpu_sort       = 0;
  std::vector<thrust::complex<T>> out_m1_s0;
  assert(run_cufinufft<T>(type, dim, nmodes, 1, 1, tol, opts_m1_s0, x, y, z, s, t, u, c,
                          out_m1_s0) == 0);

  cufinufft_opts opts_m1_s1 = opts_auto;
  opts_m1_s1.gpu_method     = 1;
  opts_m1_s1.gpu_sort       = 1;
  std::vector<thrust::complex<T>> out_m1_s1;
  assert(run_cufinufft<T>(type, dim, nmodes, 1, 1, tol, opts_m1_s1, x, y, z, s, t, u, c,
                          out_m1_s1) == 0);

  assert(bitwise_equal(out_m1_s0, out_m1_s1));
  assert(bitwise_equal(ref, out_m1_s1));

  cufinufft_opts opts_m2 = opts_auto;
  opts_m2.gpu_method     = 2;
  std::vector<thrust::complex<T>> out_m2;
  const int ier_m2 = run_cufinufft<T>(type, dim, nmodes, 1, 1, tol, opts_m2, x, y, z, s,
                                      t, u, c, out_m2);
  if (ier_m2 == 0) {
    assert(bitwise_equal(out_m1_s1, out_m2));
  } else {
    assert(ier_m2 == FINUFFT_ERR_INSUFFICIENT_SHMEM);
  }
}

// 3. Accuracy vs exact dirft{1,2,3}d across tolerances and upsampfacs
template<typename T>
void test_accuracy_type13(int dim, int type, T tol, double checktol, double sigma) {
  const int64_t nmodes[3] = {dim == 1 ? 96 : (dim == 2 ? 16 : 6),
                             dim >= 2 ? (dim == 2 ? 20 : 8) : 1, dim == 3 ? 10 : 1};
  const int M             = (dim == 1) ? 1200 : (dim == 2 ? 800 : 400);
  const int N_t3          = (type == 3) ? (dim == 1 ? 96 : (dim == 2 ? 100 : 60)) : 0;
  const int iflag         = 1;

  std::vector<T> x, y, z, s, t, u;
  std::vector<thrust::complex<T>> c;
  fill_random_points<T>(dim, M, N_t3, nmodes, 2000 + dim * 100 + type * 10, x, y, z, s, t,
                        u, c, false);

  const std::size_t n_out = (type == 3) ? static_cast<std::size_t>(N_t3)
                                        : static_cast<std::size_t>(nmodes[0]) *
                                              (dim >= 2 ? nmodes[1] : 1) *
                                              (dim >= 3 ? nmodes[2] : 1);
  std::vector<thrust::complex<T>> exact(n_out);
  if (type == 1) {
    if (dim == 1) dirft1d1<int64_t>(M, x, c, iflag, nmodes[0], exact);
    if (dim == 2) dirft2d1<int64_t>(M, x, y, c, iflag, nmodes[0], nmodes[1], exact);
    if (dim == 3)
      dirft3d1<int64_t>(M, x, y, z, c, iflag, nmodes[0], nmodes[1], nmodes[2], exact);
  } else {
    if (dim == 1) dirft1d3<int64_t>(M, x, c, iflag, N_t3, s, exact);
    if (dim == 2) dirft2d3<int64_t>(M, x, y, c, iflag, N_t3, s, t, exact);
    if (dim == 3) dirft3d3<int64_t>(M, x, y, z, c, iflag, N_t3, s, t, u, exact);
  }

  // Test Method 0 (auto), Method 1 (GM), and Method 2 (SM when it fits)
  std::vector<thrust::complex<T>> out_m1;
  for (int method : {0, 1, 2}) {
    cufinufft_opts opts;
    cufinufft_default_opts(&opts);
    opts.gpu_deterministic = 1;
    opts.gpu_method        = method;
    opts.upsampfac         = sigma;

    std::vector<thrust::complex<T>> got;
    const int ier = run_cufinufft<T>(type, dim, nmodes, iflag, 1, tol, opts, x, y, z, s,
                                     t, u, c, got);
    if (method == 2 && ier == FINUFFT_ERR_INSUFFICIENT_SHMEM) continue;
    assert(ier == 0);
    const double err = scaled_rel_l2(exact, got);
    if (!(err < checktol)) {
      fprintf(stderr,
              "FAIL acc prec=%s dim=%d type=%d method=%d sigma=%.2f tol=%.1e err=%.3e >= "
              "%.3e\n",
              std::is_same_v<T, float> ? "f" : "d", dim, type, method, sigma,
              static_cast<double>(tol), err, checktol);
    }
    assert(err < checktol);
    if (method == 1) out_m1 = got;
    if (method == 2) assert(bitwise_equal(out_m1, got));
  }
}

// 4. Type-2 deterministic no-op: gpu_deterministic=0 and gpu_deterministic=1
// produce bit-exact identical results and match exact dirft{1,2,3}d2.
void test_type2_deterministic_noop(int dim, double tol, double checktol) {
  const int64_t nmodes[3] = {dim == 1 ? 96 : (dim == 2 ? 16 : 6),
                             dim >= 2 ? (dim == 2 ? 20 : 8) : 1, dim == 3 ? 10 : 1};
  const int M             = (dim == 1) ? 1200 : (dim == 2 ? 800 : 400);
  const int iflag         = -1;

  std::vector<double> x, y, z, s, t, u;
  std::vector<thrust::complex<double>> dummy_c;
  fill_random_points<double>(dim, M, 0, nmodes, 3000 + dim * 50, x, y, z, s, t, u,
                             dummy_c, false);

  const std::size_t n_modes_tot = static_cast<std::size_t>(nmodes[0]) *
                                  (dim >= 2 ? nmodes[1] : 1) * (dim >= 3 ? nmodes[2] : 1);
  std::mt19937_64 rng(4000 + dim);
  std::uniform_real_distribution<double> u11(-1.0, 1.0);
  std::vector<thrust::complex<double>> fk(n_modes_tot);
  for (auto &v : fk) v = thrust::complex<double>(u11(rng), u11(rng));

  std::vector<thrust::complex<double>> exact(M);
  if (dim == 1) dirft1d2<int64_t>(M, x, exact, iflag, nmodes[0], fk);
  if (dim == 2) dirft2d2<int64_t>(M, x, y, exact, iflag, nmodes[0], nmodes[1], fk);
  if (dim == 3)
    dirft3d2<int64_t>(M, x, y, z, exact, iflag, nmodes[0], nmodes[1], nmodes[2], fk);

  for (double scale : {1.0, 1e-20, 1e20}) {
    std::vector<thrust::complex<double>> fk_scaled(n_modes_tot);
    for (std::size_t i = 0; i < n_modes_tot; ++i) fk_scaled[i] = fk[i] * scale;

    cufinufft_opts opts0;
    cufinufft_default_opts(&opts0);
    opts0.gpu_deterministic = 0;
    opts0.gpu_method        = 0;
    opts0.upsampfac         = 2.0;

    cufinufft_opts opts1    = opts0;
    opts1.gpu_deterministic = 1;

    std::vector<thrust::complex<double>> out_nodet, out_det;
    assert(run_cufinufft<double>(2, dim, nmodes, iflag, 1, tol, opts0, x, y, z, s, t, u,
                                 fk_scaled, out_nodet) == 0);
    assert(run_cufinufft<double>(2, dim, nmodes, iflag, 1, tol, opts1, x, y, z, s, t, u,
                                 fk_scaled, out_det) == 0);
    assert(bitwise_equal(out_nodet, out_det));

    const double rel = scaled_rel_l2(exact, out_det, scale);
    if (!(rel < checktol)) {
      fprintf(stderr, "FAIL Type-2 dim=%d tol=%.1e scale=%.1e rel=%.3e >= %.3e\n", dim,
              tol, scale, rel, checktol);
    }
    assert(rel < checktol);
  }
}

// 5. Edge cases: zeros, extreme scales (1e-20, 1e20), NaN, Inf, batched mixed, invalid
// methods
template<typename T> void test_edge_cases() {
  const int64_t nmodes[3] = {32, 16, 1};
  const int dim           = 2;
  const int M             = 500;
  const T tol             = std::is_same_v<T, float> ? T(1e-4) : T(1e-9);
  const double checktol   = std::is_same_v<T, float> ? 2e-3 : 2e-8;

  std::vector<T> x, y, z, s, t, u;
  std::vector<thrust::complex<T>> c_base;
  fill_random_points<T>(dim, M, 0, nmodes, 5555, x, y, z, s, t, u, c_base, false);

  std::vector<thrust::complex<T>> exact(nmodes[0] * nmodes[1]);
  dirft2d1<int64_t>(M, x, y, c_base, 1, nmodes[0], nmodes[1], exact);

  for (int method : {1, 2}) {
    cufinufft_opts opts;
    cufinufft_default_opts(&opts);
    opts.gpu_deterministic = 1;
    opts.gpu_method        = method;

    // 5a. All-zero strengths -> exact zero output
    {
      std::vector<thrust::complex<T>> c_zero(M, thrust::complex<T>(0, 0));
      std::vector<thrust::complex<T>> out;
      assert(run_cufinufft<T>(1, dim, nmodes, 1, 1, tol, opts, x, y, z, s, t, u, c_zero,
                              out) == 0);
      for (const auto &v : out) assert(v.real() == T(0) && v.imag() == T(0));
    }

    // 5b. Extreme magnitude strengths: 1e-20 and 1e+20
    for (double scale : {1e-20, 1e20}) {
      std::vector<thrust::complex<T>> c_scaled(M);
      for (int i = 0; i < M; ++i)
        c_scaled[i] = thrust::complex<T>(static_cast<T>(c_base[i].real() * scale),
                                         static_cast<T>(c_base[i].imag() * scale));
      std::vector<thrust::complex<T>> out;
      assert(run_cufinufft<T>(1, dim, nmodes, 1, 1, tol, opts, x, y, z, s, t, u, c_scaled,
                              out) == 0);
      assert(scaled_rel_l2(exact, out, scale) < checktol);
    }

    // 5c. NaN propagation (falls back to FP spread kernel)
    {
      auto c_nan = c_base;
      c_nan[M / 2] =
          thrust::complex<T>(std::numeric_limits<T>::quiet_NaN(), static_cast<T>(0));
      std::vector<thrust::complex<T>> out;
      assert(run_cufinufft<T>(1, dim, nmodes, 1, 1, tol, opts, x, y, z, s, t, u, c_nan,
                              out) == 0);
      bool has_nan = false;
      for (const auto &v : out)
        if (std::isnan(v.real()) || std::isnan(v.imag())) has_nan = true;
      assert(has_nan);
    }

    // 5d. Inf propagation (falls back to FP spread kernel)
    {
      auto c_inf = c_base;
      c_inf[M / 3] =
          thrust::complex<T>(std::numeric_limits<T>::infinity(), static_cast<T>(0));
      std::vector<thrust::complex<T>> out;
      assert(run_cufinufft<T>(1, dim, nmodes, 1, 1, tol, opts, x, y, z, s, t, u, c_inf,
                              out) == 0);
      bool has_nonfinite = false;
      for (const auto &v : out)
        if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) has_nonfinite = true;
      assert(has_nonfinite);
    }

    // 5e. Batched transform (ntransf = 3: normal, all-zero, scaled)
    {
      std::vector<thrust::complex<T>> c_batch(3 * M);
      for (int i = 0; i < M; ++i) {
        c_batch[i]         = c_base[i];
        c_batch[M + i]     = thrust::complex<T>(0, 0);
        c_batch[2 * M + i] = c_base[i] * T(2.5);
      }
      std::vector<thrust::complex<T>> out_batch1, out_batch2;
      assert(run_cufinufft<T>(1, dim, nmodes, 1, 3, tol, opts, x, y, z, s, t, u, c_batch,
                              out_batch1) == 0);
      assert(run_cufinufft<T>(1, dim, nmodes, 1, 3, tol, opts, x, y, z, s, t, u, c_batch,
                              out_batch2) == 0);
      assert(bitwise_equal(out_batch1, out_batch2));
      const std::size_t nm = static_cast<std::size_t>(nmodes[0]) * nmodes[1];
      for (std::size_t i = 0; i < nm; ++i) {
        assert(out_batch1[nm + i].real() == T(0) && out_batch1[nm + i].imag() == T(0));
      }
    }
  }

  // 5f. Method 3 and Method 4 with gpu_deterministic = 1 must return
  // FINUFFT_ERR_METHOD_NOTVALID
  for (int bad_method : {3, 4}) {
    for (int t_bad : {1, 3}) {
      cufinufft_opts opts;
      cufinufft_default_opts(&opts);
      opts.gpu_deterministic = 1;
      opts.gpu_method        = bad_method;
      cuplan<T> plan         = nullptr;
      const int64_t n3[3]    = {16, 16, 16};
      const int ier          = api_makeplan<T>(t_bad, 3, n3, 1, 1, tol, &plan, &opts);
      assert(ier == FINUFFT_ERR_METHOD_NOTVALID);
    }
  }

  // 5g. Type 2 accepts gpu_deterministic = 1 as a no-op
  {
    cufinufft_opts opts;
    cufinufft_default_opts(&opts);
    opts.gpu_deterministic = 1;
    opts.gpu_method        = 0;
    cuplan<T> plan         = nullptr;
    assert(api_makeplan<T>(2, 2, nmodes, 1, 1, tol, &plan, &opts) == 0);
    assert(api_destroy<T>(plan) == 0);
  }

  // 5h. Extreme dynamic-range spike (1e6 spike over 1e-3 background) at tol=1e-9:
  // exercises adaptive 1-limb -> 2-limb switch and M1==M2 bit-identity.
  if constexpr (std::is_same_v<T, double>) {
    std::vector<thrust::complex<double>> c_spike(M);
    for (int i = 0; i < M; ++i) c_spike[i] = c_base[i] * 1e-3;
    c_spike[0] = thrust::complex<double>(1e6, -5e5);
    cufinufft_opts o1, o2;
    cufinufft_default_opts(&o1);
    cufinufft_default_opts(&o2);
    o1.gpu_deterministic = 1;
    o1.gpu_method        = 1;
    o2.gpu_deterministic = 1;
    o2.gpu_method        = 2;
    std::vector<thrust::complex<double>> out1, out2;
    assert(run_cufinufft<double>(1, dim, nmodes, 1, 1, 1e-9, o1, x, y, z, s, t, u,
                                 c_spike, out1) == 0);
    assert(run_cufinufft<double>(1, dim, nmodes, 1, 1, 1e-9, o2, x, y, z, s, t, u,
                                 c_spike, out2) == 0);
    assert(bitwise_equal(out1, out2));
    std::vector<thrust::complex<double>> ref(
        static_cast<std::size_t>(nmodes[0]) * nmodes[1]);
    dirft2d1<int64_t>(M, x, y, c_spike, 1, nmodes[0], nmodes[1], ref);
    assert(scaled_rel_l2(ref, out1) < 2e-8);
  }
}

// 6. Two-limb reconstruction of small negative cells
// (both host unit test on fp_reconstruct_scalar and GPU gpu_spreadinterponly=1).
void test_fp_reconstruct_regression() {
  // 6a. Direct host check on fp_reconstruct_scalar for small negative cells.
  for (int B : {30, 38, 45}) {
    const double inv_s_lo      = std::ldexp(1.0, -B);
    const long long pow2B      = 1LL << B;
    const long long cases[][2] = {
        {0LL, -1LL},
        {0LL, -1000LL},
        {-1LL, pow2B - 1000LL},
        {-1LL, pow2B - 1LL},
        {-(1LL << 25) - 1LL, pow2B - (1LL << (B - 10))},
        {-(1LL << 25), -1LL},
    };
    for (const auto &hl : cases) {
      const long long H = hl[0];
      const long long L = hl[1];
      const double got =
          cufinufft::fixedpoint::fp_reconstruct_scalar(H, L, B, 1.0, inv_s_lo);
      const double exact = static_cast<double>(H) + static_cast<double>(L) * inv_s_lo;
      const double rel   = std::fabs(got - exact) / std::fabs(exact);
      assert(rel < 2e-16);
    }
  }

  // 6b. GPU spread-only (gpu_spreadinterponly = 1) double 2-limb test (tol = 1e-12):
  // M = 10000 with one large c_max = 1e6 alongside isolated tiny negative cells
  // (forces 2-limb; catches the old ~8.7e-4 negative-cell reconstruction error).
  const int64_t nmodes[3] = {256, 1, 1};
  const int M             = 10000;
  std::vector<double> x(M, -0.75 * PI), y, z, s, t, u;
  std::vector<thrust::complex<double>> c(M, thrust::complex<double>(0.0, 0.0));
  // Keep supports (ns = 13) disjoint by >= 32 cells on the 256-point grid.
  x[0] = -0.5 * PI;
  c[0] = thrust::complex<double>(1e6, -1e6);
  x[1] = 0.25 * PI + 0.003;
  c[1] = thrust::complex<double>(-1e-10, -5e-11);
  x[2] = 0.75 * PI - 0.005;
  c[2] = thrust::complex<double>(-1e-13, -2e-13);

  cufinufft_opts opts_ref;
  cufinufft_default_opts(&opts_ref);
  opts_ref.gpu_deterministic    = 0;
  opts_ref.gpu_spreadinterponly = 1;
  opts_ref.gpu_method           = 1;
  opts_ref.upsampfac            = 2.0;

  std::vector<thrust::complex<double>> ref;
  assert(run_cufinufft<double>(1, 1, nmodes, 1, 1, 1e-12, opts_ref, x, y, z, s, t, u, c,
                               ref) == 0);

  std::vector<thrust::complex<double>> out_m1;
  for (int method : {1, 2}) {
    cufinufft_opts opts_det    = opts_ref;
    opts_det.gpu_deterministic = 1;
    opts_det.gpu_method        = method;
    std::vector<thrust::complex<double>> got;
    assert(run_cufinufft<double>(1, 1, nmodes, 1, 1, 1e-12, opts_det, x, y, z, s, t, u, c,
                                 got) == 0);
    int tiny_neg_checked      = 0;
    int very_tiny_neg_checked = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double mag = std::hypot(ref[i].real(), ref[i].imag());
      if (mag >= 1e-14) {
        const double err =
            std::hypot(got[i].real() - ref[i].real(), got[i].imag() - ref[i].imag());
        const double rel = err / mag;
        if (!(rel < 1e-6)) {
          fprintf(stderr,
                  "FAIL two-limb reconstruction method=%d cell=%zu ref=(%.3e,%.3e) "
                  "got=(%.3e,%.3e) rel=%.3e\n",
                  method, i, ref[i].real(), ref[i].imag(), got[i].real(), got[i].imag(),
                  rel);
        }
        assert(rel < 1e-6);
        if (ref[i].real() < 0.0 && ref[i].imag() < 0.0 && mag < 1e-9) ++tiny_neg_checked;
        if (ref[i].real() < 0.0 && ref[i].imag() < 0.0 && mag < 1e-12)
          ++very_tiny_neg_checked;
      }
    }
    assert(tiny_neg_checked >= 8);
    assert(very_tiny_neg_checked >= 3);
    if (method == 1) out_m1 = got;
    if (method == 2) assert(bitwise_equal(out_m1, got));
  }
}

// 7. Partial-batch test: opts.gpu_maxbatchsize = 2 with ntransf = 5 (batches 2, 2, 1).
template<typename T> void test_partial_batch(int type, T tol, double checktol) {
  const int dim           = 2;
  const int64_t nmodes[3] = {16, 20, 1};
  const int M             = 600;
  const int N_t3          = (type == 3) ? 80 : 0;
  const int ntransf       = 5;
  const int iflag         = 1;

  std::vector<T> x, y, z, s, t, u;
  std::vector<thrust::complex<T>> c_dummy;
  fill_random_points<T>(dim, M, N_t3, nmodes, 7700 + type, x, y, z, s, t, u, c_dummy,
                        false);

  const std::size_t n_out_one = (type == 3)
                                    ? static_cast<std::size_t>(N_t3)
                                    : static_cast<std::size_t>(nmodes[0]) * nmodes[1];

  std::mt19937_64 rng(7800 + type);
  std::uniform_real_distribution<double> u11(-1.0, 1.0);
  std::vector<thrust::complex<T>> c_all(static_cast<std::size_t>(ntransf) * M);
  std::vector<std::vector<thrust::complex<T>>> exact_slices(ntransf);
  const double scales[ntransf] = {1.0, 1e-3, 0.0, 2.5, 0.25};
  for (int tr = 0; tr < ntransf; ++tr) {
    std::vector<thrust::complex<T>> c_slice(M);
    for (int i = 0; i < M; ++i) {
      c_slice[i] = thrust::complex<T>(static_cast<T>(scales[tr] * u11(rng)),
                                      static_cast<T>(scales[tr] * u11(rng)));
      c_all[static_cast<std::size_t>(tr) * M + i] = c_slice[i];
    }
    if (scales[tr] == 0.0) {
      exact_slices[tr].assign(n_out_one, thrust::complex<T>(0, 0));
    } else {
      exact_slices[tr].resize(n_out_one);
      if (type == 1) {
        dirft2d1<int64_t>(M, x, y, c_slice, iflag, nmodes[0], nmodes[1],
                          exact_slices[tr]);
      } else {
        dirft2d3<int64_t>(M, x, y, c_slice, iflag, N_t3, s, t, exact_slices[tr]);
      }
    }
  }

  std::vector<thrust::complex<T>> out_m1;
  for (int method : {1, 2}) {
    cufinufft_opts opts;
    cufinufft_default_opts(&opts);
    opts.gpu_deterministic = 1;
    opts.gpu_method        = method;
    opts.gpu_maxbatchsize  = 2;

    std::vector<thrust::complex<T>> out1, out2;
    assert(run_cufinufft<T>(type, dim, nmodes, iflag, ntransf, tol, opts, x, y, z, s, t,
                            u, c_all, out1) == 0);
    assert(run_cufinufft<T>(type, dim, nmodes, iflag, ntransf, tol, opts, x, y, z, s, t,
                            u, c_all, out2) == 0);
    assert(bitwise_equal(out1, out2));

    for (int tr = 0; tr < ntransf; ++tr) {
      std::vector<thrust::complex<T>> got_slice(
          out1.begin() + static_cast<std::ptrdiff_t>(tr * n_out_one),
          out1.begin() + static_cast<std::ptrdiff_t>((tr + 1) * n_out_one));
      if (scales[tr] == 0.0) {
        for (const auto &v : got_slice) assert(v.real() == T(0) && v.imag() == T(0));
      } else {
        const double rel = scaled_rel_l2(exact_slices[tr], got_slice);
        assert(rel < checktol);
      }
    }
    if (method == 1) out_m1 = out1;
    if (method == 2) assert(bitwise_equal(out_m1, out1));
  }
}

// 8. Direct kernel evaluation (gpu_kerevalmeth = 0) deterministic test (1D/2D f/d).
template<typename T> void test_kerevalmeth_direct(int dim, T tol, double checktol) {
  const int64_t nmodes[3] = {dim == 1 ? 64 : 16, dim >= 2 ? 20 : 1, 1};
  const int M             = (dim == 1) ? 800 : 500;
  const int iflag         = 1;

  std::vector<T> x, y, z, s, t, u;
  std::vector<thrust::complex<T>> c;
  fill_random_points<T>(dim, M, 0, nmodes, 8100 + dim, x, y, z, s, t, u, c, true);

  const std::size_t n_out =
      static_cast<std::size_t>(nmodes[0]) * (dim >= 2 ? nmodes[1] : 1);
  std::vector<thrust::complex<T>> exact(n_out);
  if (dim == 1) dirft1d1<int64_t>(M, x, c, iflag, nmodes[0], exact);
  if (dim == 2) dirft2d1<int64_t>(M, x, y, c, iflag, nmodes[0], nmodes[1], exact);

  cufinufft_opts base;
  cufinufft_default_opts(&base);
  base.gpu_deterministic    = 1;
  base.gpu_kerevalmeth      = 0;

  cufinufft_opts opts_m1_s0 = base;
  opts_m1_s0.gpu_method     = 1;
  opts_m1_s0.gpu_sort       = 0;
  std::vector<thrust::complex<T>> out_m1_s0, out_m1_s0_rep;
  assert(run_cufinufft<T>(1, dim, nmodes, iflag, 1, tol, opts_m1_s0, x, y, z, s, t, u, c,
                          out_m1_s0) == 0);
  assert(run_cufinufft<T>(1, dim, nmodes, iflag, 1, tol, opts_m1_s0, x, y, z, s, t, u, c,
                          out_m1_s0_rep) == 0);
  assert(bitwise_equal(out_m1_s0, out_m1_s0_rep));
  assert(scaled_rel_l2(exact, out_m1_s0) < checktol);

  cufinufft_opts opts_m1_s1 = base;
  opts_m1_s1.gpu_method     = 1;
  opts_m1_s1.gpu_sort       = 1;
  std::vector<thrust::complex<T>> out_m1_s1;
  assert(run_cufinufft<T>(1, dim, nmodes, iflag, 1, tol, opts_m1_s1, x, y, z, s, t, u, c,
                          out_m1_s1) == 0);
  assert(bitwise_equal(out_m1_s0, out_m1_s1));

  cufinufft_opts opts_m2 = base;
  opts_m2.gpu_method     = 2;
  std::vector<thrust::complex<T>> out_m2;
  const int ier_m2 = run_cufinufft<T>(1, dim, nmodes, iflag, 1, tol, opts_m2, x, y, z, s,
                                      t, u, c, out_m2);
  if (ier_m2 == 0) {
    assert(bitwise_equal(out_m1_s1, out_m2));
  } else {
    assert(ier_m2 == FINUFFT_ERR_INSUFFICIENT_SHMEM);
  }
}

// 9. Spread-only (gpu_spreadinterponly = 1) deterministic test in float (2D Type 1):
// verifies GM (sort=0, sort=1) and SM bit-exactness plus accuracy vs FP reference.
void test_spreadonly_float_2d() {
  const int64_t nmodes[3] = {64, 48, 1};
  const int M             = 4000;
  const float tol         = 1e-4f;

  std::vector<float> x, y, z, s, t, u;
  std::vector<thrust::complex<float>> c;
  fill_random_points<float>(2, M, 0, nmodes, 9400, x, y, z, s, t, u, c,
                            /*clustered=*/true);

  cufinufft_opts opts_ref;
  cufinufft_default_opts(&opts_ref);
  opts_ref.gpu_deterministic    = 0;
  opts_ref.gpu_spreadinterponly = 1;
  opts_ref.gpu_method           = 1;
  opts_ref.upsampfac            = 2.0;

  std::vector<thrust::complex<float>> ref;
  assert(run_cufinufft<float>(1, 2, nmodes, 1, 1, tol, opts_ref, x, y, z, s, t, u, c,
                              ref) == 0);

  cufinufft_opts opts_m1_s0    = opts_ref;
  opts_m1_s0.gpu_deterministic = 1;
  opts_m1_s0.gpu_method        = 1;
  opts_m1_s0.gpu_sort          = 0;
  std::vector<thrust::complex<float>> out_m1_s0, out_m1_s0_rep;
  assert(run_cufinufft<float>(1, 2, nmodes, 1, 1, tol, opts_m1_s0, x, y, z, s, t, u, c,
                              out_m1_s0) == 0);
  assert(run_cufinufft<float>(1, 2, nmodes, 1, 1, tol, opts_m1_s0, x, y, z, s, t, u, c,
                              out_m1_s0_rep) == 0);
  assert(bitwise_equal(out_m1_s0, out_m1_s0_rep));

  cufinufft_opts opts_m1_s1 = opts_m1_s0;
  opts_m1_s1.gpu_sort       = 1;
  std::vector<thrust::complex<float>> out_m1_s1;
  assert(run_cufinufft<float>(1, 2, nmodes, 1, 1, tol, opts_m1_s1, x, y, z, s, t, u, c,
                              out_m1_s1) == 0);
  assert(bitwise_equal(out_m1_s0, out_m1_s1));

  cufinufft_opts opts_m2 = opts_m1_s0;
  opts_m2.gpu_method     = 2;
  std::vector<thrust::complex<float>> out_m2;
  assert(run_cufinufft<float>(1, 2, nmodes, 1, 1, tol, opts_m2, x, y, z, s, t, u, c,
                              out_m2) == 0);
  assert(bitwise_equal(out_m1_s0, out_m2));

  assert(scaled_rel_l2(ref, out_m1_s0) < 5e-5);
}

// 10. 3D double tol = 1e-9 (ns = 10 <= 10) dynamic-range spike with gpu_method = 2 (SM):
// plan reserves 1-limb shmem, runtime selects 2-limb, and SM delegates to bit-identical
// GM when 2-limb shmem exceeds opt-in shared memory.
void test_3d_double_spike_sm_to_gm_handoff(const GpuCapabilities &gpu) {
  const int64_t nmodes[3] = {6, 8, 8};
  const int M             = 5000;
  const double tol        = 1e-9; // upsampfac = 2.0 -> ns = 10 <= 10

  std::vector<double> x, y, z, s, t, u;
  std::vector<thrust::complex<double>> c_spike;
  fill_random_points<double>(3, M, 0, nmodes, 9500, x, y, z, s, t, u, c_spike, false);
  c_spike[0] = thrust::complex<double>(1e6, 0.0);
  for (int i = 1; i < M; ++i) c_spike[i] = c_spike[i] * 1e-3;

  double c_max   = 0.0;
  double sum_abs = 0.0;
  for (const auto &v : c_spike) {
    const double ar = std::fabs(v.real());
    const double ai = std::fabs(v.imag());
    c_max           = std::max(c_max, std::max(ar, ai));
    sum_abs += ar + ai;
  }
  const double c_mean_abs = sum_abs / (2.0 * static_cast<double>(M));
  const auto sc_check =
      cufinufft::fixedpoint::fp_scale<double>::compute(M, c_max, c_mean_abs, tol, 3, 10);
  assert(!sc_check.single_limb);

  cufinufft_opts o1, o2;
  cufinufft_default_opts(&o1);
  cufinufft_default_opts(&o2);
  o1.gpu_deterministic = 1;
  o1.gpu_method        = 1;
  o1.upsampfac         = 2.0;
  o2.gpu_deterministic = 1;
  o2.gpu_method        = 2;
  o2.upsampfac         = 2.0;
  // Default gpu_maxsubprobsize = 1024 caps bin <= 10 (2-limb tile 20^3 * 32 B = 256 KB,
  // exceeding opt-in shmem on GPUs up to 227 KB); lift the cap if opt-in shmem >= 256 KB
  // so heuristics still pick a 1-limb tile whose 2-limb footprint overflows opt-in shmem.
  if (20ULL * 20 * 20 * 32 <= static_cast<std::size_t>(gpu.max_smem_per_block_optin)) {
    o2.gpu_maxsubprobsize = 8192;
  }

  std::vector<thrust::complex<double>> out1, out2, out2_rep;
  assert(run_cufinufft<double>(1, 3, nmodes, 1, 1, tol, o1, x, y, z, s, t, u, c_spike,
                               out1) == 0);
  assert(run_cufinufft<double>(1, 3, nmodes, 1, 1, tol, o2, x, y, z, s, t, u, c_spike,
                               out2) == 0);
  assert(run_cufinufft<double>(1, 3, nmodes, 1, 1, tol, o2, x, y, z, s, t, u, c_spike,
                               out2_rep) == 0);
  assert(bitwise_equal(out1, out2));
  assert(bitwise_equal(out2, out2_rep));

  std::vector<thrust::complex<double>> ref(
      static_cast<std::size_t>(nmodes[0]) * nmodes[1] * nmodes[2]);
  dirft3d1<int64_t>(M, x, y, z, c_spike, 1, nmodes[0], nmodes[1], nmodes[2], ref);
  assert(scaled_rel_l2(ref, out2) < 2e-8);
}

// 11. Dynamic shared memory attribute after cudaDeviceReset(): cudaDeviceReset() resets
// cudaFuncAttributeMaxDynamicSharedMemorySize back to 48 KB; verify a 3D float
// SM deterministic plan requiring > 48 KB dynamic shmem succeeds cleanly both
// before and after cudaDeviceReset() and matches bit-for-bit.
void test_post_device_reset_sm(const GpuCapabilities &gpu) {
  const int64_t nmodes[3] = {16, 16, 16};
  const int M             = 2000;
  const float tol         = 2e-5f; // upsampfac = 2.0 -> ns = 6, rounded_ns = 6

  std::vector<float> x, y, z, s, t, u;
  std::vector<thrust::complex<float>> c;
  fill_random_points<float>(3, M, 0, nmodes, 9100, x, y, z, s, t, u, c, true);

  cufinufft_opts opts;
  cufinufft_default_opts(&opts);
  opts.gpu_deterministic       = 1;
  opts.gpu_method              = 2;
  opts.upsampfac               = 2.0;
  // (9 + 6)^3 * 16 B = 54000 B > 48 KB (49152 B), fits on all >= 64 KB opt-in GPUs.
  constexpr int kBigShmemBytes = 15 * 15 * 15 * 16;
  if (gpu.max_smem_per_block_optin >= kBigShmemBytes) {
    opts.gpu_binsizex = 9;
    opts.gpu_binsizey = 9;
    opts.gpu_binsizez = 9;
  }

  std::vector<thrust::complex<float>> out_before, out_after;
  assert(run_cufinufft<float>(1, 3, nmodes, 1, 1, tol, opts, x, y, z, s, t, u, c,
                              out_before) == 0);
  assert(cudaDeviceReset() == cudaSuccess);
  assert(run_cufinufft<float>(1, 3, nmodes, 1, 1, tol, opts, x, y, z, s, t, u, c,
                              out_after) == 0);
  assert(bitwise_equal(out_before, out_after));
}

} // namespace

int main() {
  const auto gpu = GpuCapabilities::query(0);
  printf("cufinufft_deterministic_test: cc=%d.%d shmem=%d B fp32:fp64=%d:1 (DW %s)\n",
         gpu.cc_major, gpu.cc_minor, gpu.max_smem_per_block_optin,
         gpu.single_to_double_perf_ratio,
         gpu.single_to_double_perf_ratio >= cufinufft::dwmath::LOW_FP64_PERF_RATIO
             ? "ACTIVE"
             : "inactive");

  // 1. Device DW Horner unit tests (all widths 2..DW_HORNER_MAX_NS)
  test_device_dw_math();
  printf("  [PASS] device DW Horner evaluation (w = 2..%d)\n",
         cufinufft::dwmath::DW_HORNER_MAX_NS);

  // 2. 5-run bit-exactness, Method 1 == Method 2, gpu_sort=0 == gpu_sort=1
  for (int dim = 1; dim <= 3; ++dim) {
    for (int type : {1, 3}) {
      test_bit_exactness_and_invariance<float>(dim, type, 1e-4f);
      test_bit_exactness_and_invariance<double>(dim, type, 1e-9);
      test_bit_exactness_and_invariance<double>(dim, type, 1e-11);
      test_bit_exactness_and_invariance<double>(dim, type, 1e-12);
    }
  }
  printf("  [PASS] 5-run bit-exactness, M1==M2, sort0==sort1 (1D/2D/3D, f/d, T1/T3)\n");

  // 3. Accuracy vs dirft{1,2,3}d across tol & upsampfac
  for (int dim = 1; dim <= 3; ++dim) {
    for (int type : {1, 3}) {
      // float: tol = 1e-4, sigma = 2.0 and 1.25
      test_accuracy_type13<float>(dim, type, 1e-4f, 2e-3, 2.0);
      test_accuracy_type13<float>(dim, type, 1e-4f, 2e-3, 1.25);

      // double, sigma = 2.0: tol = 1e-9 (ns=10, 1-limb; DW on low-FP64 GPUs),
      // 1e-11 (ns=12, 2-limb; DW on low-FP64 GPUs), 1e-12 (ns=13, 2-limb FP64)
      test_accuracy_type13<double>(dim, type, 1e-9, 2e-8, 2.0);
      test_accuracy_type13<double>(dim, type, 1e-11, 2e-10, 2.0);
      test_accuracy_type13<double>(dim, type, 1e-12, 2e-11, 2.0);

      // double, sigma = 1.25: tol = 1e-8 and 1e-9
      test_accuracy_type13<double>(dim, type, 1e-8, 2e-7, 1.25);
      test_accuracy_type13<double>(dim, type, 1e-9, 5e-8, 1.25);
    }
  }
  printf("  [PASS] Type-1/Type-3 deterministic accuracy vs dirft (sigma=2.0 & 1.25)\n");

  // 4. Type-2 deterministic no-op and accuracy vs dirft
  for (int dim = 1; dim <= 3; ++dim) {
    test_type2_deterministic_noop(dim, 1e-9, 2e-8);
    test_type2_deterministic_noop(dim, 1e-11, 2e-10);
    test_type2_deterministic_noop(dim, 1e-12, 2e-11);
  }
  printf("  [PASS] Type-2 deterministic no-op & accuracy vs dirft (tol=1e-9, 1e-11, "
         "1e-12)\n");

  // 5. Edge cases (zeros, 1e-20/1e20, dynamic-range spike, NaN, Inf, batching, invalid
  // methods)
  test_edge_cases<float>();
  test_edge_cases<double>();
  printf("  [PASS] edge cases (zeros, 1e-20/1e20, spike, NaN/Inf, batching, invalid "
         "methods)\n");

  // 6. Two-limb reconstruction of small negative cells
  test_fp_reconstruct_regression();
  printf("  [PASS] two-limb reconstruction of small negative cells\n");

  // 7. Partial-batch test (gpu_maxbatchsize = 2, ntransf = 5)
  for (int type : {1, 3}) {
    test_partial_batch<float>(type, 1e-4f, 2e-3);
    test_partial_batch<double>(type, 1e-9, 2e-8);
    test_partial_batch<double>(type, 1e-12, 2e-11);
  }
  printf("  [PASS] partial-batch deterministic transforms (maxbatchsize=2, ntransf=5)\n");

  // 8. Direct kernel evaluation (gpu_kerevalmeth = 0)
  for (int dim : {1, 2}) {
    test_kerevalmeth_direct<float>(dim, 1e-4f, 2e-3);
    test_kerevalmeth_direct<double>(dim, 1e-9, 2e-8);
    test_kerevalmeth_direct<double>(dim, 1e-12, 2e-11);
  }
  printf("  [PASS] direct kernel evaluation (gpu_kerevalmeth=0, 1D/2D, f/d)\n");

  // 9. Spread-only deterministic test in float (2D Type 1, GM & SM)
  test_spreadonly_float_2d();
  printf("  [PASS] float 2D Type-1 spread-only (gpu_spreadinterponly=1, GM & SM)\n");

  // 10. 3D double tol=1e-9 dynamic-range spike SM->GM handoff
  test_3d_double_spike_sm_to_gm_handoff(gpu);
  printf("  [PASS] 3D double tol=1e-9 spike runtime 2-limb SM->GM handoff\n");

  // 11. Dynamic shared memory attribute after cudaDeviceReset() (3D float SM > 48 KB)
  test_post_device_reset_sm(gpu);
  printf(
      "  [PASS] dynamic shared memory attribute after cudaDeviceReset (3D float SM)\n");

  printf("cufinufft_deterministic_test: ALL PASSED\n");
  return 0;
}
