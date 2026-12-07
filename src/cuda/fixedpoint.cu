// Fixed-point accumulator reconstruction kernels for deterministic spreading.
// Lives in a single TU so the kernels are registered once under RDC=OFF.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include <cuComplex.h>
#include <cuda_runtime.h>

#include <cufinufft/contrib/helper_cuda.h>
#include <cufinufft/fixedpoint.hpp>
#include <cufinufft/types.hpp>
#include <finufft_common/defines.h>

namespace cufinufft {
namespace fixedpoint {

namespace {
constexpr std::int64_t kReconstructThreads = 256;
constexpr std::int64_t kMaxBlocks          = 65535;

unsigned grid_blocks(std::int64_t nf) noexcept {
  return static_cast<unsigned>(std::min<std::int64_t>(
      (nf + kReconstructThreads - 1) / kReconstructThreads, kMaxBlocks));
}
} // namespace

template<typename T>
static __global__ void fp_to_complex(const fp_complex<T> *FINUFFT_RESTRICT src,
                                     cuda_complex<T> *FINUFFT_RESTRICT dst,
                                     std::int64_t nf, fp_scale<T> sc) {
  for (std::int64_t i = static_cast<std::int64_t>(blockDim.x) * blockIdx.x + threadIdx.x;
       i < nf; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
    if constexpr (std::is_same_v<T, float>) {
      const fp_cell_1limb v = src[i];
      dst[i] =
          make_cuFloatComplex(fp_reconstruct_float(v.re, sc.inv_scale1, sc.inv_scale2),
                              fp_reconstruct_float(v.im, sc.inv_scale1, sc.inv_scale2));
    } else {
      const fp_cell_2limb v = src[i];
      dst[i]                = make_cuDoubleComplex(
          fp_reconstruct_scalar(v.re_hi, v.re_lo, sc.B, sc.inv_s_hi, sc.inv_s_lo),
          fp_reconstruct_scalar(v.im_hi, v.im_lo, sc.B, sc.inv_s_hi, sc.inv_s_lo));
    }
  }
}

template<typename T>
void launch_fp_to_complex(const fp_complex<T> *src, cuda_complex<T> *dst, std::int64_t nf,
                          const fp_scale<T> &sc, cudaStream_t stream) {
  if (nf <= 0) return;
  fp_to_complex<T>
      <<<grid_blocks(nf), static_cast<unsigned>(kReconstructThreads), 0, stream>>>(
          src, dst, nf, sc);
  THROW_IF_CUDA_ERROR();
}

template void launch_fp_to_complex<float>(const fp_complex<float> *,
                                          cuda_complex<float> *, std::int64_t,
                                          const fp_scale<float> &, cudaStream_t);
template void launch_fp_to_complex<double>(const fp_complex<double> *,
                                           cuda_complex<double> *, std::int64_t,
                                           const fp_scale<double> &, cudaStream_t);

static __global__ void fp_single_to_double_inplace_kernel(
    cuda_complex<double> *buf, std::int64_t nf, double inv_s1) {
  static_assert(sizeof(cuda_complex<double>) == sizeof(fp_cell_1limb),
                "In-place single-limb double dequantize requires 16-byte complex cells");
  for (std::int64_t i = static_cast<std::int64_t>(blockDim.x) * blockIdx.x + threadIdx.x;
       i < nf; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
    fp_cell_1limb v;
    std::memcpy(&v, buf + i, sizeof(v));
    buf[i] = make_cuDoubleComplex(fp_reconstruct_single_double(v.re, inv_s1),
                                  fp_reconstruct_single_double(v.im, inv_s1));
  }
}

void launch_fp_single_to_double_inplace(cuda_complex<double> *buf, std::int64_t nf,
                                        double inv_s1, cudaStream_t stream) {
  if (nf <= 0) return;
  fp_single_to_double_inplace_kernel<<<
      grid_blocks(nf), static_cast<unsigned>(kReconstructThreads), 0, stream>>>(buf, nf,
                                                                                inv_s1);
  THROW_IF_CUDA_ERROR();
}

} // namespace fixedpoint
} // namespace cufinufft
