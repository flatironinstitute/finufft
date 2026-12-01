// "setpts" stage: cufinufft_plan_t<T>::setpts and the type-1/2 helper.
// Mirrors CPU src/setpts.cpp.

#include <cstdint>
#include <iostream>

#include <cufinufft/contrib/helper_cuda.h>
#include <cufinufft/contrib/helper_math.h>

#include <cufinufft.h>
#include <cufinufft/fft.hpp>
#include <cufinufft/heuristics.hpp>

#include <cufinufft/spreadinterp.hpp>
#include <cufinufft/types.hpp>
#include <cufinufft/utils.hpp>

#include <finufft_common/constants.h>
#include <finufft_errors.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>

template<typename T>
void cufinufft_plan_t<T>::setpts_type12(int M_, const T *d_kx, const T *d_ky,
                                        const T *d_kz)
/*
    "setNUpts" stage (in single or double precision).

    In this stage, we
        (1) set the number and locations of nonuniform points
        (2) allocate gpu arrays with size determined by number of nupts
        (3) rescale x,y,z coordinates for spread/interp (on gpu, rescaled
            coordinates are stored)
        (4) determine the spread/interp properties that only relates to the
            locations of nupts (see spreadinterp.cu for what has been done in
            function cuspread_<method>_prop() )

        See ../docs/cppdoc.md for main user-facing documentation.
        Here is the old developer docs, which are useful only to translate
        the argument names from the user-facing ones:

    Input:
    M                 number of nonuniform points
    d_kx, d_ky, d_kz  gpu array of x,y,z locations of sources (each a size M
                      T array) in [-pi, pi). set h_kz to "NULL" if dimension
                      is less than 3. same for h_ky for dimension 1.
    N, d_s, d_t, d_u  not used for type1, type2. set to 0 and NULL.

    Input/Output:
    d_plan            pointer to a CUFINUFFT_PLAN_S. Variables and arrays inside
                      the plan are set and allocated.

        Returned value:
        a status flag: 0 if success, otherwise an error occurred

Notes: the type T means either single or double, matching the
    precision of the library version called.

    Melody Shih 07/25/19; Barnett 2/16/21 moved out docs.
*/
{
  M = M_;

  // With no NU points, or no modes on a type 1/2 plan, nothing is sorted or
  // spread; the output is still zeroed but we can skip the rest of the setpts stage.
  std::int64_t nmodes = 1;
  for (int idim = 0; idim < dim; ++idim) nmodes *= std::int64_t(mstu[idim]);
  if (M == 0 || (type != 3 && nmodes == 0)) return;

  allocate_nupts();

  kxyz = {d_kx, d_ky, d_kz};

  indexSort();

  if (opts.debug) {
    printf("[cufinufft] plan->M=%d\n", M);
  }
}

template<typename T>
void cufinufft_plan_t<T>::setpts(int nj, const T *d_kx, const T *d_ky, const T *d_kz,
                                 int nk, const T *d_s, const T *d_t, const T *d_u) {
  DeviceSwitcher switcher(opts.gpu_device_id);
  // type 1 and type 2 setpts
  if (type == 1 || type == 2) {
    return setpts_type12(nj, d_kx, d_ky, d_kz);
  }
  // type 3 setpts

  // This code follows the same implementation of the CPU code in finufft and uses similar
  // variables names where possible. However, the use of GPU routines and paradigms make
  // it harder to follow. To understand the code, it is recommended to read the CPU code
  // first.

  cuda::std::array<const T *, 3> d_kxyz = {d_kx, d_ky, d_kz};
  cuda::std::array<const T *, 3> d_stu  = {d_s, d_t, d_u};

  M = nj;
  N = nk;
  if (N < 0) {
    fprintf(stderr, "[cufinufft] Invalid N (%d): cannot be negative.\n", N);
    throw finufft::exception(FINUFFT_ERR_NUM_NU_PTS_INVALID);
  }
  if (N > MAX_NF) {
    fprintf(stderr, "[cufinufft] Invalid N (%d): cannot be greater than %d.\n", N,
            MAX_NF);
    throw finufft::exception(FINUFFT_ERR_NUM_NU_PTS_INVALID);
  }
  // With no NU points or no type-3 targets we can skip the rest of the setpts stage,
  if (M == 0 || N == 0) return;
  if (dim > 0 && d_s == nullptr) {
    fprintf(stderr, "[%s] Error: d_s is nullptr but dim > 0.\n", __func__);
    throw finufft::exception(FINUFFT_ERR_INVALID_ARGUMENT);
  }

  if (dim > 1 && d_t == nullptr) {
    fprintf(stderr, "[%s] Error: d_t is nullptr but dim > 1.\n", __func__);
    throw finufft::exception(FINUFFT_ERR_INVALID_ARGUMENT);
  }

  if (dim > 2 && d_u == nullptr) {
    fprintf(stderr, "[%s] Error: d_u is nullptr but dim > 2.\n", __func__);
    throw finufft::exception(FINUFFT_ERR_INVALID_ARGUMENT);
  }

  using namespace cufinufft::utils;
  // int64: set_nhg_type3's nf can overflow CUFINUFFT_BIGINT (int32) for a single large
  // dimension, so nf123 must stay wide until the MAX_NF check below.
  cuda::std::array<std::int64_t, 3> nf123_wide{1, 1, 1};
  for (int idim = 0; idim < dim; ++idim) {
    // special treatment of M==0/N==0, because arraywidcen doesn't work in that case
    if (M>0) {
      const auto [xx, cc] = arraywidcen<T>(M, d_kxyz[idim], thrust_policy(), stream);
      type3_params.X[idim]          = xx;
      type3_params.C[idim]          = cc;
    } else {
      type3_params.X[idim] = type3_params.C[idim] = 0;
    }
    if (N>0) {
      const auto [SS, DD] = arraywidcen<T>(N, d_stu[idim], thrust_policy(), stream);
      type3_params.S[idim]          = SS;
      type3_params.D[idim]          = DD;
    } else {
      type3_params.S[idim] = type3_params.D[idim] = 0;
    }
    const auto [nfnf, hh, gamgam] = set_nhg_type3(type3_params.S[idim], type3_params.X[idim]);
    nf123_wide[idim]              = nfnf;
    type3_params.h[idim]          = hh;
    type3_params.gam[idim]        = gamgam;
  }
  if (opts.debug) {
    printf("[%s]", __func__);
    printf("\tM=%d N=%d\n", M, N);
    printf("\tX1=%.3g C1=%.3g S1=%.3g D1=%.3g gam1=%g nf1=%lld h1=%.3g\t\n",
           type3_params.X[0], type3_params.C[0], type3_params.S[0], type3_params.D[0],
           type3_params.gam[0], (long long)nf123_wide[0], type3_params.h[0]);
    if (dim > 1) {
      printf("\tX2=%.3g C2=%.3g S2=%.3g D2=%.3g gam2=%g nf2=%lld h2=%.3g\n",
             type3_params.X[1], type3_params.C[1], type3_params.S[1], type3_params.D[1],
             type3_params.gam[1], (long long)nf123_wide[1], type3_params.h[1]);
    }
    if (dim > 2) {
      printf("\tX3=%.3g C3=%.3g S3=%.3g D3=%.3g gam3=%g nf3=%lld h3=%.3g\n",
             type3_params.X[2], type3_params.C[2], type3_params.S[2], type3_params.D[2],
             type3_params.gam[2], (long long)nf123_wide[2], type3_params.h[2]);
    }
  }
  // FIXME: MAX_NF might be too small...
  // Guard the fwBatch allocation, nf * batchsize. Checked multiply first: the int64
  // product can overflow before the comparison (issue #890).
  const auto nf_wide = cufinufft::spreadinterp::nf_product_checked(nf123_wide, dim);
  // Only known here: nf123 comes from the type-3 params computed above. The outer plan is
  // spread-only, so this resolves to 1 unless the user set gpu_maxbatchsize.
  batchsize = cufinufft::common::choose_batchsize<T>(gpu, opts, ntransf, nf_wide);
  if (batchsize > MAX_NF / nf_wide) { // fwBatch is nf*batchsize
    fprintf(stderr,
            "[%s t3] fwBatch would be bigger than MAX_NF, not attempting malloc!\n",
            __func__);
    throw finufft::exception(FINUFFT_ERR_MAXNALLOC);
  }
  // Safe to narrow now: nf_wide <= MAX_NF/batchsize and every factor is positive.
  for (int idim = 0; idim < dim; ++idim) nf123[idim] = CUFINUFFT_BIGINT(nf123_wide[idim]);
  nf = CUFINUFFT_BIGINT(nf_wide);

  for (int idim = 0; idim < dim; ++idim) {
    resize_discard(kxyzp[idim], M);
    kxyz[idim] = dethrust(kxyzp[idim]);
    resize_discard(STUp[idim], N);
    STU[idim] = dethrust(STUp[idim]);
  }
  resize_discard(prephase, M);
  resize_discard(deconv, N);

  // NOTE: init-captures are not allowed for extended __host__ __device__ lambdas

  for (int idim = 0; idim < dim; ++idim) {
    const auto ig = T(1) / type3_params.gam[idim];
    const auto C  = -type3_params.C[idim];
    thrust::transform(
        thrust_policy(), d_kxyz[idim], d_kxyz[idim] + M, dethrust(kxyzp[idim]),
        [ig, C] __host__ __device__(const T x) -> T { return (x + C) * ig; });
  }
  if (type3_params.D[0] != 0 || type3_params.D[1] != 0 || type3_params.D[2] != 0) {
    // if ky is null, use kx for ky and kz
    // this is not the most efficient implementation, but it is the most compact
    const auto iterator =
        thrust::make_zip_iterator(thrust::make_tuple(d_kx,
                                                     // to avoid out of bounds access, use
                                                     // kx if ky is null
                                                     (dim > 1) ? d_ky : d_kx,
                                                     // same idea as above
                                                     (dim > 2) ? d_kz : d_kx));
    const auto D        = type3_params.D;
    const auto realsign = iflag >= 0 ? T(1) : T(-1);
    thrust::transform(thrust_policy(), iterator, iterator + M, dethrust(prephase),
                      [D, realsign] __host__
                      __device__(const thrust::tuple<T, T, T> &tuple) -> cuda_complex<T> {
                        const auto [x, y, z] = tuple;
                        // no branching because D[1] and D[2] are 0 if dim < 2 and dim < 3
                        // this is generally faster on GPU
                        const auto phase     = D[0] * x + D[1] * y + D[2] * z;
                        // TODO: nvcc should have the sincos function
                        //       check the cos + i*sin
                        //       ref: https://en.wikipedia.org/wiki/Cis_(mathematics)
                        return cuda_complex<T>{std::cos(phase),
                                               std::sin(phase) * realsign};
                      });
  } else {
    thrust::fill(thrust_policy(), dethrust(prephase), dethrust(prephase) + M,
                 cuda_complex<T>{1, 0});
  }

  for (int idim = 0; idim < dim; ++idim) {
    const auto scale = type3_params.h[idim] * type3_params.gam[idim];
    const auto D     = -type3_params.D[idim];
    thrust::transform(thrust_policy(), d_stu[idim], d_stu[idim] + N, dethrust(STUp[idim]),
                      [scale, D] __host__
                      __device__(const T s) -> T { return scale * (s + D); });
  }
  { // here we declare phi_hat1, phi_hat2, and phi_hat3
    // and the precomputed data for the fseries kernel
    using namespace cufinufft::common;

    std::array<T, 3 * MAX_NQUAD> nuft_precomp_z{};
    std::array<T, 3 * MAX_NQUAD> nuft_precomp_f{};
    gpu_scratch<T> d_nuft_precomp_z(3 * MAX_NQUAD, alloc);
    gpu_scratch<T> d_nuft_precomp_f(3 * MAX_NQUAD, alloc);
    cuda::std::array<gpu_array<T>, 3> phi_hat123(
        {gpu_array<T>{0, alloc}, gpu_array<T>{0, alloc}, gpu_array<T>{0, alloc}});
    for (int idim = 0; idim < dim; ++idim) phi_hat123[idim].resize(N);
    for (int idim = 0; idim < dim; ++idim)
      onedim_nuft_kernel_precomp<T>(nuft_precomp_f.data() + idim * MAX_NQUAD,
                                    nuft_precomp_z.data() + idim * MAX_NQUAD, spopts);
    // copy the precomputed data to the device
    checkCudaErrors(
        cudaMemcpyAsync(d_nuft_precomp_z.data(), nuft_precomp_z.data(),
                        sizeof(nuft_precomp_z), cudaMemcpyHostToDevice, stream));
    checkCudaErrors(
        cudaMemcpyAsync(d_nuft_precomp_f.data(), nuft_precomp_f.data(),
                        sizeof(nuft_precomp_f), cudaMemcpyHostToDevice, stream));
    nuft_kernel_compute(dim, {N, N, N}, d_nuft_precomp_f.data(), d_nuft_precomp_z.data(),
                        STU, phi_hat123, spopts.nspread, stream);

    const auto is_c_finite = std::isfinite(type3_params.C[0]) &&
                             std::isfinite(type3_params.C[1]) &&
                             std::isfinite(type3_params.C[2]);
    const auto is_c_nonzero =
        type3_params.C[0] != 0 || type3_params.C[1] != 0 || type3_params.C[2] != 0;

    const auto phi_hat_iterator = thrust::make_zip_iterator(
        thrust::make_tuple(phi_hat123[0].data(),
                           // to avoid out of bounds access, use phi_hat1 if dim < 2
                           dim > 1 ? phi_hat123[1].data() : phi_hat123[0].data(),
                           // to avoid out of bounds access, use phi_hat1 if dim < 3
                           dim > 2 ? phi_hat123[2].data() : phi_hat123[0].data()));
    auto xdim = dim;
    thrust::transform(thrust_policy(), phi_hat_iterator, phi_hat_iterator + N,
                      dethrust(deconv),
                      [xdim] __host__
                      __device__(const thrust::tuple<T, T, T> tuple) -> cuda_complex<T> {
                        auto phiHat = thrust::get<0>(tuple);
                        // in case dim < 2 or dim < 3, multiply by 1
                        phiHat *= (xdim > 1) ? thrust::get<1>(tuple) : T(1);
                        phiHat *= (xdim > 2) ? thrust::get<2>(tuple) : T(1);
                        return {T(1) / phiHat, T(0)};
                      });

    if (is_c_finite && is_c_nonzero) {
      const auto c1       = type3_params.C[0];
      const auto c2       = type3_params.C[1];
      const auto c3       = type3_params.C[2];
      const auto d1       = -type3_params.D[0];
      const auto d2       = -type3_params.D[1];
      const auto d3       = -type3_params.D[2];
      const auto realsign = iflag >= 0 ? T(1) : T(-1);
      // passing d_s three times if dim == 1 because d_t and d_u are not allocated
      // passing d_s and d_t if dim == 2 because d_u is not allocated
      const auto phase_iterator = thrust::make_zip_iterator(
          thrust::make_tuple(d_s, dim > 1 ? d_t : d_s, dim > 2 ? d_u : d_s));
      thrust::transform(
          thrust_policy(), phase_iterator, phase_iterator + N, dethrust(deconv),
          dethrust(deconv),
          [c1, c2, c3, d1, d2, d3, realsign] __host__
          __device__(const thrust::tuple<T, T, T> tuple,
                     cuda_complex<T> deconv) -> cuda_complex<T> {
            // d2 and d3 are 0 if dim < 2 and dim < 3
            const auto phase = c1 * (thrust::get<0>(tuple) + d1) +
                               c2 * (thrust::get<1>(tuple) + d2) +
                               c3 * (thrust::get<2>(tuple) + d3);
            return cuda_complex<T>{std::cos(phase), realsign * std::sin(phase)} * deconv;
          });
    }
    // exiting the block frees the memory allocated for phi_hat1, phi_hat2, and phi_hat3
    // and the precomputed data for the fseries kernel
    // since GPU memory is expensive, we should free it as soon as possible
  }

  allocate_subprob_state();

  setpts_type12(M, kxyz[0], kxyz[1], kxyz[2]);
  {
    int t2modes[]               = {nf123[0], nf123[1], nf123[2]};
    cufinufft_opts t2opts       = opts;
    t2opts.gpu_spreadinterponly = 0;
    t2opts.gpu_method           = 0;
    // The outer plan owns the batch decision; the inner type 2 must process each batch
    // in one go rather than subdividing it again (it would need an fw buffer per
    // sub-batch, and the outer spread already materialized the whole batch).
    t2opts.gpu_maxbatchsize = batchsize;
    // Release the old inner plan before allocating the new one to
    // avoid holding both in memory at the same time, which could be wasteful.
    t2_plan.reset();
    t2_plan = std::make_unique<cufinufft_plan_t<T>>(2, dim, t2modes, iflag, batchsize,
                                                    tol, t2opts);
    t2_plan->setpts_type12(N, STU[0], STU[1], STU[2]);
    if (t2_plan->spopts.spread_direction != 2) {
      fprintf(stderr, "[%s] inner t2 plan cufinufft_setpts_12 wrong direction\n",
              __func__);
    }
    // Everything a type 3 execute holds at once: CpBatch (also the inner plan's fw), fw,
    // and the inner plan's cuFFT work area.
    const std::size_t exec_bytes =
        cufinufft::exec_pool_bytes(
            std::size_t(std::max(M, t2_plan->nf)) * batchsize * sizeof(cuda_complex<T>)) +
        cufinufft::exec_pool_bytes(
            std::size_t(nf) * batchsize * sizeof(cuda_complex<T>)) +
        cufinufft::exec_pool_bytes(t2_plan->fft_worksize);
    if (exec_lease)
      exec_lease->grow(exec_bytes);
    else if (gpu.memory_pools_supported)
      exec_lease.emplace(opts.gpu_device_id, exec_bytes);
  }
}
template void cufinufft_plan_t<float>::setpts(
    int nj, const float *d_kx, const float *d_ky, const float *d_kz, int nk,
    const float *d_s, const float *d_t, const float *d_u);
template void cufinufft_plan_t<double>::setpts(
    int nj, const double *d_kx, const double *d_ky, const double *d_kz, int nk,
    const double *d_s, const double *d_t, const double *d_u);
