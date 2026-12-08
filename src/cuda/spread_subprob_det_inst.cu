// Per-dim instantiation TU: deterministic subproblem spread (gpu_method = 2,
// gpu_deterministic = 1). Compiled three times by CMake with -DCUFINUFFT_DIM={1,2,3}.

#include "spreadinterp_common.cuh"
#include "spreadinterp_dw_common.cuh"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

#include <cufinufft/dw_math.hpp>
#include <cufinufft/fixedpoint.hpp>
#include <cufinufft/spreadinterp.hpp>
#include <poet/poet.hpp>

#ifndef CUFINUFFT_DIM
#error "CUFINUFFT_DIM must be defined to 1, 2, or 3 (set by CMake)"
#endif

namespace cufinufft {
namespace spreadinterp {

template<typename T, int ndim, int ns, bool SingleLimb>
__device__ __forceinline__ void flush_soa_to_global(
    const cuda::std::array<int, 3> &binsizes, const cuda::std::array<int, ndim> &offset,
    const cuda::std::array<int, 3> &nf123,
    std::conditional_t<SingleLimb, fixedpoint::fp_cell_1limb, fixedpoint::fp_cell_2limb>
        *fw_fp,
    const long long *sh_base, int N) {
  const long long *const sh0 = sh_base;
  const long long *const sh1 = sh_base + N;
  if constexpr (SingleLimb) {
    shared_mem_copy_helper<T, ndim, ns>(
        binsizes, offset, nf123, [fw_fp, sh0, sh1](int idx_shared, int idx_global) {
          fixedpoint::fp_cell_1limb cell{sh0[idx_shared], sh1[idx_shared]};
          fixedpoint::fp_flush_to_global(fw_fp + idx_global, cell);
        });
  } else {
    const long long *const sh2 = sh_base + 2 * N;
    const long long *const sh3 = sh_base + 3 * N;
    shared_mem_copy_helper<T, ndim, ns>(
        binsizes, offset, nf123,
        [fw_fp, sh0, sh1, sh2, sh3](int idx_shared, int idx_global) {
          fixedpoint::fp_cell_2limb cell{sh0[idx_shared], sh1[idx_shared],
                                         sh2[idx_shared], sh3[idx_shared]};
          fixedpoint::fp_flush_to_global(fw_fp + idx_global, cell);
        });
  }
}

// Deterministic subproblem spreading kernel using fixed-point integer atomics
// in SoA shared memory and global memory.
template<typename T, int KEREVALMETH, int ndim, int ns, bool SingleLimb>
__global__ FINUFFT_FLATTEN void spread_subprob_det(
    cufinufft_gpu_data<T> p, const cuda_complex<T> *c,
    std::conditional_t<SingleLimb, fixedpoint::fp_cell_1limb, fixedpoint::fp_cell_2limb>
        *fw_fp,
    fixedpoint::fp_scale<T> sc) {
  extern __shared__ unsigned long long sharedbuf_fp[];
  auto *sh_base             = reinterpret_cast<long long *>(sharedbuf_fp);

  const T sigma             = p.sigma;
  const T es_c              = p.es_c;
  const T es_beta           = p.es_beta;

  auto info                 = compute_subprob_block_info<T, ndim>(p, blockIdx.x);
  auto &binsizes            = info.binsizes;
  auto &offset              = info.offset;
  const int ptstart         = info.ptstart;
  const int nupts           = info.nupts;

  constexpr auto ns_2       = (ns + 1) / 2;
  constexpr auto rounded_ns = ns_2 * 2;

  int N                     = 1;
  for (int idim = 0; idim < ndim; ++idim) N *= binsizes[idim] + rounded_ns;

  constexpr int n_planes = SingleLimb ? 2 : 4;
  for (int i = threadIdx.x; i < n_planes * N; i += blockDim.x) {
    sh_base[i] = 0LL;
  }

  __syncthreads();

  long long *const sh0 = sh_base;
  long long *const sh1 = sh_base + N;

  auto add_shared      = [&](int idx, const cuda_complex<T> &v) {
    if constexpr (std::is_same_v<T, float>) {
      fixedpoint::fp_atomic_add_shared_soa(sh0, sh1, idx, v);
    } else if constexpr (SingleLimb) {
      fixedpoint::fp_atomic_add_d1_shared_soa(sh0, sh1, idx, v, sc.s1);
    } else {
      fixedpoint::fp_atomic_add_shared_soa(sh0, sh1, sh_base + 2 * N, sh_base + 3 * N,
                                           idx, v, sc);
    }
  };

  for (int i = threadIdx.x; i < nupts; i += blockDim.x) {
    const int idx       = ptstart + i;
    const auto nuptsidx = loadReadOnly(p.idxnupts + idx);
    auto [ker, start]   = get_kerval_and_local_start<T, KEREVALMETH, ndim, ns>(
        nuptsidx, p.xyz, p.nf123, offset, sigma, es_c, es_beta);

    auto cnow = loadReadOnly(c + nuptsidx);
    if constexpr (std::is_same_v<T, float>) {
      cnow = fixedpoint::fp_prescale_float(cnow, sc);
    }
    if constexpr (ndim == 1) {
      const auto ofs = start[0] + ns_2;
      for (int xx = 0; xx < ns; ++xx) {
        add_shared(xx + ofs, cnow * ker[0][xx]);
      }
    }
    if constexpr (ndim == 2) {
      const auto delta_y = binsizes[0] + rounded_ns;
      const auto ofs0    = (start[1] + ns_2) * delta_y + start[0] + ns_2;
      for (int yy = 0; yy < ns; ++yy) {
        const auto ofs   = ofs0 + yy * delta_y;
        const auto cnowy = cnow * ker[1][yy];
        for (int xx = 0; xx < ns; ++xx) {
          add_shared(xx + ofs, cnowy * ker[0][xx]);
        }
      }
    }
    if constexpr (ndim == 3) {
      const auto delta_y = binsizes[0] + rounded_ns;
      const auto delta_z = delta_y * (binsizes[1] + rounded_ns);
      const auto ofs0 =
          (start[2] + ns_2) * delta_z + (start[1] + ns_2) * delta_y + (start[0] + ns_2);
      for (int zz = 0; zz < ns; ++zz) {
        const auto cnowz = cnow * ker[2][zz];
        const auto ofs1  = ofs0 + zz * delta_z;
        for (int yy = 0; yy < ns; ++yy) {
          const auto cnowy = cnowz * ker[1][yy];
          const auto ofs   = ofs1 + yy * delta_y;
          for (int xx = 0; xx < ns; ++xx) {
            add_shared(xx + ofs, cnowy * ker[0][xx]);
          }
        }
      }
    }
  }

  __syncthreads();

  flush_soa_to_global<T, ndim, ns, SingleLimb>(binsizes, offset, p.nf123, fw_fp, sh_base,
                                               N);
}

// Double-word deterministic subproblem spreading kernel for double precision on
// low-FP64 GPUs (sigma = 2.0, Horner evaluation, ns <= DW_HORNER_MAX_NS).
template<int ndim, int ns, bool SingleLimb>
__global__ FINUFFT_FLATTEN void spread_subprob_det_dw(
    cufinufft_gpu_data<double> p, const cuda_complex<double> *c,
    std::conditional_t<SingleLimb, fixedpoint::fp_cell_1limb, fixedpoint::fp_cell_2limb>
        *fw_fp,
    int exp_shift, float pow2B) {
  extern __shared__ unsigned long long sharedbuf_fp[];
  auto *sh_base             = reinterpret_cast<long long *>(sharedbuf_fp);

  auto info                 = compute_subprob_block_info<double, ndim>(p, blockIdx.x);
  auto &binsizes            = info.binsizes;
  auto &offset              = info.offset;
  const int ptstart         = info.ptstart;
  const int nupts           = info.nupts;

  constexpr auto ns_2       = (ns + 1) / 2;
  constexpr auto rounded_ns = ns_2 * 2;

  int N                     = 1;
  for (int idim = 0; idim < ndim; ++idim) N *= binsizes[idim] + rounded_ns;

  constexpr int n_planes = SingleLimb ? 2 : 4;
  for (int i = threadIdx.x; i < n_planes * N; i += blockDim.x) {
    sh_base[i] = 0LL;
  }

  __syncthreads();

  long long *const sh0 = sh_base;
  long long *const sh1 = sh_base + N;

  auto add_shared      = [&](int idx, const dwmath::dwc &v) {
    if constexpr (SingleLimb) {
      fixedpoint::fp_atomic_add_dw1_shared_soa(sh0, sh1, idx, v, pow2B);
    } else {
      fixedpoint::fp_atomic_add_dw_shared_soa(sh0, sh1, sh_base + 2 * N, sh_base + 3 * N,
                                              idx, v, pow2B);
    }
  };

  for (int i = threadIdx.x; i < nupts; i += blockDim.x) {
    const int idx       = ptstart + i;
    const auto nuptsidx = loadReadOnly(p.idxnupts + idx);
    dwmath::dw ker_x[ns];
    const int sx =
        eval_kerval_local_dim_dw<ns>(p.xyz[0], nuptsidx, p.nf123[0], offset[0], ker_x);

    const dwmath::dwc cnow =
        dwmath::dwc_from_double_scaled(loadReadOnly(c + nuptsidx), exp_shift);
    if constexpr (ndim == 1) {
      const auto ofs = sx + ns_2;
#pragma unroll
      for (int xx = 0; xx < ns; ++xx) {
        add_shared(xx + ofs, dwmath::dwc_mul_dw(cnow, ker_x[xx]));
      }
    }
    if constexpr (ndim == 2) {
      dwmath::dw ker_y[ns];
      const int sy =
          eval_kerval_local_dim_dw<ns>(p.xyz[1], nuptsidx, p.nf123[1], offset[1], ker_y);
      const auto delta_y = binsizes[0] + rounded_ns;
      const auto ofs0    = (sy + ns_2) * delta_y + sx + ns_2;
      for (int yy = 0; yy < ns; ++yy) {
        const auto ofs          = ofs0 + yy * delta_y;
        const dwmath::dwc cnowy = dwmath::dwc_mul_dw(cnow, ker_y[yy]);
#pragma unroll
        for (int xx = 0; xx < ns; ++xx) {
          add_shared(xx + ofs, dwmath::dwc_mul_dw(cnowy, ker_x[xx]));
        }
      }
    }
    if constexpr (ndim == 3) {
      dwmath::dw ker_y[ns];
      dwmath::dw ker_z[ns];
      const int sy =
          eval_kerval_local_dim_dw<ns>(p.xyz[1], nuptsidx, p.nf123[1], offset[1], ker_y);
      const int sz =
          eval_kerval_local_dim_dw<ns>(p.xyz[2], nuptsidx, p.nf123[2], offset[2], ker_z);
      const auto delta_y = binsizes[0] + rounded_ns;
      const auto delta_z = delta_y * (binsizes[1] + rounded_ns);
      const auto ofs0    = (sz + ns_2) * delta_z + (sy + ns_2) * delta_y + (sx + ns_2);
      for (int zz = 0; zz < ns; ++zz) {
        const dwmath::dwc cnowz = dwmath::dwc_mul_dw(cnow, ker_z[zz]);
        const auto ofs1         = ofs0 + zz * delta_z;
        for (int yy = 0; yy < ns; ++yy) {
          const dwmath::dwc cnowy = dwmath::dwc_mul_dw(cnowz, ker_y[yy]);
          const auto ofs          = ofs1 + yy * delta_y;
#pragma unroll
          for (int xx = 0; xx < ns; ++xx) {
            add_shared(xx + ofs, dwmath::dwc_mul_dw(cnowy, ker_x[xx]));
          }
        }
      }
    }
  }

  __syncthreads();

  flush_soa_to_global<double, ndim, ns, SingleLimb>(binsizes, offset, p.nf123, fw_fp,
                                                    sh_base, N);
}

// Cannot reuse cufinufft_set_shared_memory: deterministic double selects 1-limb
// vs. 2-limb tile sizes dynamically per transform.
static void set_det_dynamic_shmem(const void *kernel, std::size_t shmem_bytes) {
  checkCudaErrors(
      ::cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shmem_bytes)));
}

template<typename T, int KEREVALMETH, int ndim, int ns, bool SingleLimb>
static void launch_subprob_det_kernel(
    const cufinufft_gpu_data<T> &gpu_data, const cuda_complex<T> *c_t,
    std::conditional_t<SingleLimb, fixedpoint::fp_cell_1limb, fixedpoint::fp_cell_2limb>
        *fw_fp,
    const fixedpoint::fp_scale<T> &sc, std::size_t shmem_bytes, cudaStream_t stream) {
  set_det_dynamic_shmem(reinterpret_cast<const void *>(
                            spread_subprob_det<T, KEREVALMETH, ndim, ns, SingleLimb>),
                        shmem_bytes);
  if (gpu_data.totalnumsubprob > 0) {
    spread_subprob_det<T, KEREVALMETH, ndim, ns, SingleLimb>
        <<<gpu_data.totalnumsubprob, 256, shmem_bytes, stream>>>(gpu_data, c_t, fw_fp,
                                                                 sc);
    THROW_IF_CUDA_ERROR();
  }
}

template<int ndim, int ns, bool SingleLimb>
static void launch_subprob_det_double(
    const cufinufft_gpu_data<double> &gpu_data, const cuda_complex<double> *c_t,
    std::conditional_t<SingleLimb, fixedpoint::fp_cell_1limb, fixedpoint::fp_cell_2limb>
        *fw_fp,
    const fixedpoint::fp_scale<double> &sc, bool use_dw, std::size_t shmem_bytes,
    cudaStream_t stream) {
  using CellT = std::conditional_t<SingleLimb, fixedpoint::fp_cell_1limb,
                                   fixedpoint::fp_cell_2limb>;
  checkCudaErrors(
      cudaMemsetAsync(fw_fp, 0, std::size_t(gpu_data.nf) * sizeof(CellT), stream));
  if constexpr (ns <= dwmath::DW_HORNER_MAX_NS) {
    if (use_dw) {
      const float pow2B = SingleLimb ? sc.pow2B1 : sc.pow2B;
      set_det_dynamic_shmem(
          reinterpret_cast<const void *>(spread_subprob_det_dw<ndim, ns, SingleLimb>),
          shmem_bytes);
      if (gpu_data.totalnumsubprob > 0) {
        spread_subprob_det_dw<ndim, ns, SingleLimb>
            <<<gpu_data.totalnumsubprob, 256, shmem_bytes, stream>>>(gpu_data, c_t, fw_fp,
                                                                     sc.exp_shift, pow2B);
        THROW_IF_CUDA_ERROR();
      }
      return;
    }
  }
  if (gpu_data.opts.gpu_kerevalmeth == 1) {
    launch_subprob_det_kernel<double, 1, ndim, ns, SingleLimb>(gpu_data, c_t, fw_fp, sc,
                                                               shmem_bytes, stream);
  } else {
    launch_subprob_det_kernel<double, 0, ndim, ns, SingleLimb>(gpu_data, c_t, fw_fp, sc,
                                                               shmem_bytes, stream);
  }
}

// Deterministic subproblem spreading CPU driver.
template<typename T, int ndim, int ns>
void spread_subprob_det_launch(const cufinufft_plan_t<T> &d_plan,
                               const cuda_complex<T> *c, cuda_complex<T> *fw,
                               int blksize) {
  if (d_plan.M <= 0) {
    if (blksize > 0 && d_plan.nf > 0) {
      checkCudaErrors(cudaMemsetAsync(
          fw, 0, std::size_t(blksize) * d_plan.nf * sizeof(cuda_complex<T>),
          d_plan.stream));
    }
    return;
  }

  constexpr int rounded_ns = ((ns + 1) / 2) * 2;
  std::size_t grid_cells =
      static_cast<std::size_t>(d_plan.opts.gpu_binsizex + rounded_ns);
  if constexpr (ndim > 1)
    grid_cells *= static_cast<std::size_t>(d_plan.opts.gpu_binsizey + rounded_ns);
  if constexpr (ndim > 2)
    grid_cells *= static_cast<std::size_t>(d_plan.opts.gpu_binsizez + rounded_ns);
  const std::size_t shmem_1limb = grid_cells * sizeof(fixedpoint::fp_cell_1limb);
  const std::size_t shmem_2limb = grid_cells * sizeof(fixedpoint::fp_cell_2limb);

  std::optional<gpu_scratch<fixedpoint::fp_complex<T>>> fw_fp;

  for (std::int64_t t = 0; t < blksize; ++t) {
    const auto *c_t = c + t * d_plan.M;
    auto *fw_t      = fw + t * d_plan.nf;

    const auto stats =
        fixedpoint::compute_abs_stats<T>(c_t, d_plan.M, d_plan.thrust_policy());
    const double c_max = stats.max_abs;
    if (c_max == 0.0) {
      checkCudaErrors(cudaMemsetAsync(
          fw_t, 0, std::size_t(d_plan.nf) * sizeof(cuda_complex<T>), d_plan.stream));
      continue;
    }
    if (!std::isfinite(c_max)) {
      // Fall back to standard FP spreading so NaN/Inf propagate faithfully.
      checkCudaErrors(cudaMemsetAsync(
          fw_t, 0, std::size_t(d_plan.nf) * sizeof(cuda_complex<T>), d_plan.stream));
      do_spread_subprob<T, ndim>(d_plan, c_t, fw_t, 1);
      continue;
    }

    if constexpr (std::is_same_v<T, float>) {
      if (!fw_fp) fw_fp.emplace(std::size_t(d_plan.nf), d_plan.alloc);
      checkCudaErrors(cudaMemsetAsync(
          fw_fp->data(), 0, std::size_t(d_plan.nf) * sizeof(fixedpoint::fp_cell_1limb),
          d_plan.stream));
      const auto sc = fixedpoint::fp_scale<float>::compute(d_plan.M, c_max);
      const cufinufft_gpu_data<float> gpu_data(d_plan);
      if (d_plan.opts.gpu_kerevalmeth == 1) {
        launch_subprob_det_kernel<float, 1, ndim, ns, true>(
            gpu_data, c_t, fw_fp->data(), sc, shmem_1limb, d_plan.stream);
      } else {
        launch_subprob_det_kernel<float, 0, ndim, ns, true>(
            gpu_data, c_t, fw_fp->data(), sc, shmem_1limb, d_plan.stream);
      }
      fixedpoint::launch_fp_to_complex<float>(fw_fp->data(), fw_t, d_plan.nf, sc,
                                              d_plan.stream);
    } else {
      const double c_mean_abs = stats.sum_abs / (2.0 * static_cast<double>(d_plan.M));
      const auto sc = fixedpoint::fp_scale<double>::compute(d_plan.M, c_max, c_mean_abs,
                                                            d_plan.tol, ndim, ns);
      const bool use_dw = use_dw_path(d_plan, ns, sc.dw_safe);
      const cufinufft_gpu_data<double> gpu_data(d_plan);

      if (sc.single_limb) {
        // 1-limb cell matches cuda_complex<double> (16 B/cell); accumulate and convert
        // in place inside fw_t.
        static_assert(
            sizeof(fixedpoint::fp_cell_1limb) == sizeof(cuda_complex<double>) &&
            alignof(fixedpoint::fp_cell_1limb) == alignof(cuda_complex<double>));
        auto *fw_fp_inplace = reinterpret_cast<fixedpoint::fp_cell_1limb *>(fw_t);
        launch_subprob_det_double<ndim, ns, true>(gpu_data, c_t, fw_fp_inplace, sc,
                                                  use_dw, shmem_1limb, d_plan.stream);
        fixedpoint::launch_fp_single_to_double_inplace(fw_t, d_plan.nf, sc.inv_s1,
                                                       d_plan.stream);
      } else {
        // Two-limb 60-90-bit path: if the plan's bin size was chosen for 1-limb shmem and
        // 2-limb exceeds device opt-in shmem (e.g. extreme dynamic range at ns <= 10),
        // delegate to GM deterministic spreading, which is bit-for-bit identical.
        if (shmem_2limb > static_cast<std::size_t>(d_plan.gpu.max_smem_per_block_optin)) {
          do_spread_nupts_driven_det<double, ndim>(d_plan, c_t, fw_t, 1);
          continue;
        }
        if (!fw_fp) fw_fp.emplace(std::size_t(d_plan.nf), d_plan.alloc);
        launch_subprob_det_double<ndim, ns, false>(gpu_data, c_t, fw_fp->data(), sc,
                                                   use_dw, shmem_2limb, d_plan.stream);
        fixedpoint::launch_fp_to_complex<double>(fw_fp->data(), fw_t, d_plan.nf, sc,
                                                 d_plan.stream);
      }
    }
  }
}

template<typename T, int Ndim> struct SpreadSubprobDetCaller {
  const cufinufft_plan_t<T> &p;
  const cuda_complex<T> *c;
  cuda_complex<T> *fw;
  int blksize;
  template<int Ns> void operator()() const {
    spread_subprob_det_launch<T, Ndim, Ns>(p, c, fw, blksize);
  }
};

template<typename T, int Ndim>
void do_spread_subprob_det(const cufinufft_plan_t<T> &p, const cuda_complex<T> *c,
                           cuda_complex<T> *fw, int blksize) {
  using namespace finufft::common;
  SpreadSubprobDetCaller<T, Ndim> caller{p, c, fw, blksize};
  using NsSeq = poet::inclusive_range<MIN_NSPREAD, MAX_NSPREAD<T>>;
  poet::dispatch(caller, std::make_tuple(poet::dispatch_param<NsSeq>{p.spopts.nspread}));
}

template void do_spread_subprob_det<float, CUFINUFFT_DIM>(const cufinufft_plan_t<float> &,
                                                          const cuda_complex<float> *,
                                                          cuda_complex<float> *, int);
template void do_spread_subprob_det<double, CUFINUFFT_DIM>(
    const cufinufft_plan_t<double> &, const cuda_complex<double> *,
    cuda_complex<double> *, int);

} // namespace spreadinterp
} // namespace cufinufft
