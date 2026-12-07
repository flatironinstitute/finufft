// Per-dim instantiation TU: deterministic nupts-driven spread (gpu_method = 1,
// gpu_deterministic = 1). Compiled three times by CMake with -DCUFINUFFT_DIM={1,2,3}.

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

// Deterministic nupts-driven spreading kernel using fixed-point integer atomics.
// For float, inputs are prescaled once per NUpt so the inner loop quantizes in FP32.
// For double, SingleLimb=true uses a 16-byte int64 complex cell (2 atomics/cell) when
// tolerance allows; SingleLimb=false uses a 32-byte redundant two-limb cell (60-90-bit).
template<typename T, int KEREVALMETH, int ndim, int ns, bool SingleLimb>
__global__ FINUFFT_FLATTEN void spread_nupts_driven_det(
    cufinufft_gpu_data<T> p, const cuda_complex<T> *c,
    std::conditional_t<SingleLimb, fixedpoint::fp_cell_1limb, fixedpoint::fp_cell_2limb>
        *fw_fp,
    fixedpoint::fp_scale<T> sc) {
  const T sigma   = p.sigma;
  const T es_c    = p.es_c;
  const T es_beta = p.es_beta;

  auto add_cell   = [&](int idx, const cuda_complex<T> &v) {
    if constexpr (std::is_same_v<T, float>) {
      fixedpoint::fp_atomic_add_global(fw_fp + idx, v);
    } else if constexpr (SingleLimb) {
      fixedpoint::fp_atomic_add_d1_global(fw_fp + idx, v, sc.s1);
    } else {
      fixedpoint::fp_atomic_add_global(fw_fp + idx, v, sc);
    }
  };

  for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < p.M;
       i += blockDim.x * gridDim.x) {
    const auto nuptsidx = loadReadOnly(p.idxnupts + i);
    auto [ker, start]   = get_kerval_and_startpos_nuptsdriven<T, KEREVALMETH, ndim, ns>(
        nuptsidx, p.xyz, p.nf123, sigma, es_c, es_beta);

    auto val = loadReadOnly(c + nuptsidx);
    if constexpr (std::is_same_v<T, float>) {
      val = fixedpoint::fp_prescale_float(val, sc);
    }
    if constexpr (ndim == 1) {
      for (int x0 = 0, ix = start[0]; x0 < ns;
           ++x0, ix       = (ix + 1 >= p.nf123[0]) ? 0 : ix + 1)
        add_cell(ix, val * ker[0][x0]);
    } else if constexpr (ndim == 2) {
      for (int y0 = 0, iy = start[1]; y0 < ns;
           ++y0, iy       = (iy + 1 >= p.nf123[1]) ? 0 : iy + 1) {
        const auto outidx0   = iy * p.nf123[0];
        cuda_complex<T> valy = val * ker[1][y0];
        for (int x0 = 0, ix = start[0]; x0 < ns;
             ++x0, ix       = (ix + 1 >= p.nf123[0]) ? 0 : ix + 1)
          add_cell(outidx0 + ix, valy * ker[0][x0]);
      }
    } else {
      for (int z0 = 0, iz = start[2]; z0 < ns;
           ++z0, iz       = (iz + 1 >= p.nf123[2]) ? 0 : iz + 1) {
        const auto outidx0   = iz * p.nf123[1] * p.nf123[0];
        cuda_complex<T> valz = val * ker[2][z0];
        for (int y0 = 0, iy = start[1]; y0 < ns;
             ++y0, iy       = (iy + 1 >= p.nf123[1]) ? 0 : iy + 1) {
          const auto outidx1   = outidx0 + iy * p.nf123[0];
          cuda_complex<T> valy = valz * ker[1][y0];
          for (int x0 = 0, ix = start[0]; x0 < ns;
               ++x0, ix       = (ix + 1 >= p.nf123[0]) ? 0 : ix + 1) {
            add_cell(outidx1 + ix, valy * ker[0][x0]);
          }
        }
      }
    }
  }
}

// Double-word deterministic nupts-driven spreading kernel for double precision on
// low-FP64 GPUs (sigma = 2.0, Horner evaluation, ns <= DW_HORNER_MAX_NS).
template<int ndim, int ns, bool SingleLimb>
__global__ FINUFFT_FLATTEN void spread_nupts_driven_det_dw(
    cufinufft_gpu_data<double> p, const cuda_complex<double> *c,
    std::conditional_t<SingleLimb, fixedpoint::fp_cell_1limb, fixedpoint::fp_cell_2limb>
        *fw_fp,
    int exp_shift, float pow2B) {
  auto add_cell = [&](int idx, const dwmath::dwc &v) {
    if constexpr (SingleLimb) {
      fixedpoint::fp_atomic_add_dw1_global(fw_fp + idx, v, pow2B);
    } else {
      fixedpoint::fp_atomic_add_dw_global(fw_fp + idx, v, pow2B);
    }
  };

  for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < p.M;
       i += blockDim.x * gridDim.x) {
    const auto nuptsidx = loadReadOnly(p.idxnupts + i);
    dwmath::dw ker_x[ns];
    const int sx =
        eval_kerval_nuptsdriven_dim_dw<ns>(p.xyz[0], nuptsidx, p.nf123[0], ker_x);

    const dwmath::dwc val =
        dwmath::dwc_from_double_scaled(loadReadOnly(c + nuptsidx), exp_shift);
    if constexpr (ndim == 1) {
      int ix = sx;
#pragma unroll
      for (int x0 = 0; x0 < ns; ++x0) {
        add_cell(ix, dwmath::dwc_mul_dw(val, ker_x[x0]));
        ix = (ix + 1 >= p.nf123[0]) ? 0 : ix + 1;
      }
    } else if constexpr (ndim == 2) {
      dwmath::dw ker_y[ns];
      const int sy =
          eval_kerval_nuptsdriven_dim_dw<ns>(p.xyz[1], nuptsidx, p.nf123[1], ker_y);
      for (int y0 = 0, iy = sy; y0 < ns; ++y0, iy = (iy + 1 >= p.nf123[1]) ? 0 : iy + 1) {
        const auto outidx0     = iy * p.nf123[0];
        const dwmath::dwc valy = dwmath::dwc_mul_dw(val, ker_y[y0]);
        int ix                 = sx;
#pragma unroll
        for (int x0 = 0; x0 < ns; ++x0) {
          add_cell(outidx0 + ix, dwmath::dwc_mul_dw(valy, ker_x[x0]));
          ix = (ix + 1 >= p.nf123[0]) ? 0 : ix + 1;
        }
      }
    } else {
      dwmath::dw ker_y[ns];
      dwmath::dw ker_z[ns];
      const int sy =
          eval_kerval_nuptsdriven_dim_dw<ns>(p.xyz[1], nuptsidx, p.nf123[1], ker_y);
      const int sz =
          eval_kerval_nuptsdriven_dim_dw<ns>(p.xyz[2], nuptsidx, p.nf123[2], ker_z);
      for (int z0 = 0, iz = sz; z0 < ns; ++z0, iz = (iz + 1 >= p.nf123[2]) ? 0 : iz + 1) {
        const auto outidx0     = iz * p.nf123[1] * p.nf123[0];
        const dwmath::dwc valz = dwmath::dwc_mul_dw(val, ker_z[z0]);
        for (int y0 = 0, iy = sy; y0 < ns;
             ++y0, iy       = (iy + 1 >= p.nf123[1]) ? 0 : iy + 1) {
          const auto outidx1     = outidx0 + iy * p.nf123[0];
          const dwmath::dwc valy = dwmath::dwc_mul_dw(valz, ker_y[y0]);
          int ix                 = sx;
#pragma unroll
          for (int x0 = 0; x0 < ns; ++x0) {
            add_cell(outidx1 + ix, dwmath::dwc_mul_dw(valy, ker_x[x0]));
            ix = (ix + 1 >= p.nf123[0]) ? 0 : ix + 1;
          }
        }
      }
    }
  }
}

template<int ndim, int ns, bool SingleLimb>
static void launch_nupts_driven_det_double(
    const cufinufft_gpu_data<double> &gpu_data, const cuda_complex<double> *c_t,
    std::conditional_t<SingleLimb, fixedpoint::fp_cell_1limb, fixedpoint::fp_cell_2limb>
        *fw_fp,
    const fixedpoint::fp_scale<double> &sc, bool use_dw, unsigned blocks,
    unsigned threads, cudaStream_t stream) {
  using CellT = std::conditional_t<SingleLimb, fixedpoint::fp_cell_1limb,
                                   fixedpoint::fp_cell_2limb>;
  checkCudaErrors(
      cudaMemsetAsync(fw_fp, 0, std::size_t(gpu_data.nf) * sizeof(CellT), stream));
  if constexpr (ns <= dwmath::DW_HORNER_MAX_NS) {
    if (use_dw) {
      const float pow2B = SingleLimb ? sc.pow2B1 : sc.pow2B;
      spread_nupts_driven_det_dw<ndim, ns, SingleLimb>
          <<<blocks, threads, 0, stream>>>(gpu_data, c_t, fw_fp, sc.exp_shift, pow2B);
      THROW_IF_CUDA_ERROR();
      return;
    }
  }
  if (gpu_data.opts.gpu_kerevalmeth == 1) {
    spread_nupts_driven_det<double, 1, ndim, ns, SingleLimb>
        <<<blocks, threads, 0, stream>>>(gpu_data, c_t, fw_fp, sc);
  } else {
    spread_nupts_driven_det<double, 0, ndim, ns, SingleLimb>
        <<<blocks, threads, 0, stream>>>(gpu_data, c_t, fw_fp, sc);
  }
  THROW_IF_CUDA_ERROR();
}

// Deterministic nupts-driven spreading CPU driver.
template<typename T, int ndim, int ns>
void spread_nupts_driven_det_launch(const cufinufft_plan_t<T> &d_plan,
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
  constexpr unsigned threads = 128;
  const unsigned blocks      = (static_cast<unsigned>(d_plan.M) + threads - 1U) / threads;

  // Single-transform fixed-point workspace (reused across transforms in the batch).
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
      do_spread_nupts_driven<T, ndim>(d_plan, c_t, fw_t, 1);
      continue;
    }

    if constexpr (std::is_same_v<T, float>) {
      if (!fw_fp) fw_fp.emplace(std::size_t(d_plan.nf), d_plan.alloc);
      checkCudaErrors(cudaMemsetAsync(
          fw_fp->data(), 0, std::size_t(d_plan.nf) * sizeof(fixedpoint::fp_cell_1limb),
          d_plan.stream));
      const auto sc = fixedpoint::fp_scale<float>::compute(d_plan.M, c_max);
      if (d_plan.opts.gpu_kerevalmeth == 1) {
        spread_nupts_driven_det<float, 1, ndim, ns, true>
            <<<blocks, threads, 0, d_plan.stream>>>(d_plan, c_t, fw_fp->data(), sc);
      } else {
        spread_nupts_driven_det<float, 0, ndim, ns, true>
            <<<blocks, threads, 0, d_plan.stream>>>(d_plan, c_t, fw_fp->data(), sc);
      }
      THROW_IF_CUDA_ERROR();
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
        launch_nupts_driven_det_double<ndim, ns, true>(
            gpu_data, c_t, fw_fp_inplace, sc, use_dw, blocks, threads, d_plan.stream);
        fixedpoint::launch_fp_single_to_double_inplace(fw_t, d_plan.nf, sc.inv_s1,
                                                       d_plan.stream);
      } else {
        if (!fw_fp) fw_fp.emplace(std::size_t(d_plan.nf), d_plan.alloc);
        launch_nupts_driven_det_double<ndim, ns, false>(
            gpu_data, c_t, fw_fp->data(), sc, use_dw, blocks, threads, d_plan.stream);
        fixedpoint::launch_fp_to_complex<double>(fw_fp->data(), fw_t, d_plan.nf, sc,
                                                 d_plan.stream);
      }
    }
  }
}

template<typename T, int Ndim> struct SpreadNuptsDrivenDetCaller {
  const cufinufft_plan_t<T> &p;
  const cuda_complex<T> *c;
  cuda_complex<T> *fw;
  int blksize;
  template<int Ns> void operator()() const {
    spread_nupts_driven_det_launch<T, Ndim, Ns>(p, c, fw, blksize);
  }
};

template<typename T, int Ndim>
void do_spread_nupts_driven_det(const cufinufft_plan_t<T> &p, const cuda_complex<T> *c,
                                cuda_complex<T> *fw, int blksize) {
  using namespace finufft::common;
  SpreadNuptsDrivenDetCaller<T, Ndim> caller{p, c, fw, blksize};
  using NsSeq = poet::inclusive_range<MIN_NSPREAD, MAX_NSPREAD<T>>;
  poet::dispatch(caller, std::make_tuple(poet::dispatch_param<NsSeq>{p.spopts.nspread}));
}

template void do_spread_nupts_driven_det<float, CUFINUFFT_DIM>(
    const cufinufft_plan_t<float> &, const cuda_complex<float> *, cuda_complex<float> *,
    int);
template void do_spread_nupts_driven_det<double, CUFINUFFT_DIM>(
    const cufinufft_plan_t<double> &, const cuda_complex<double> *,
    cuda_complex<double> *, int);

} // namespace spreadinterp
} // namespace cufinufft
