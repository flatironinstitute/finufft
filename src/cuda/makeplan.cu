// "makeplan" stage: cufinufft_plan_t<T> ctor and the helpers it calls.
// Mirrors CPU src/makeplan.cpp. Also hosts the cufft_plan RAII destructor,
// which is tied to plan setup.

#include <cstdint>
#include <iostream>
#include <map>
#include <mutex>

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
#include <thrust/device_vector.h>

cufft_plan::~cufft_plan() {
  if (handle_ != 0) {
    DeviceSwitcher switcher(device_id_);
    cufftDestroy(handle_);
  }
}

namespace {
struct device_exec_pool {
  cudaMemPool_t pool = nullptr;
  int plans               = 0; // live leases
  std::uint64_t threshold = 0; // largest lease since the pool was last empty
};
// Never destroyed: plans may outlive static destruction (e.g. freed at interpreter exit).
std::mutex &exec_pools_mutex() {
  static auto *m = new std::mutex;
  return *m;
}
std::map<int, device_exec_pool> &exec_pools() {
  static auto *pools = new std::map<int, device_exec_pool>;
  return *pools;
}

void raise_threshold(device_exec_pool &dp, std::uint64_t bytes) {
  if (bytes <= dp.threshold) return;
  if (auto err =
          cudaMemPoolSetAttribute(dp.pool, cudaMemPoolAttrReleaseThreshold, &bytes);
      err != cudaSuccess)
    throw cufinufft::cuda_exception(err, "cudaMemPoolSetAttribute");
  dp.threshold = bytes;
}
} // namespace

cufinufft::exec_pool_lease::exec_pool_lease(int device, std::size_t bytes)
    : device_(device) {
  std::lock_guard<std::mutex> lock(exec_pools_mutex());
  auto &dp = exec_pools()[device];
  if (!dp.pool) {
    cudaMemPoolProps props{};
    props.allocType     = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id   = device;
    if (auto err = cudaMemPoolCreate(&dp.pool, &props); err != cudaSuccess)
      throw cufinufft::cuda_exception(err, "cudaMemPoolCreate");
  }
  raise_threshold(dp, bytes);
  ++dp.plans;
  pool_ = dp.pool;
}

cufinufft::exec_pool_lease::~exec_pool_lease() {
  std::lock_guard<std::mutex> lock(exec_pools_mutex());
  auto &dp = exec_pools()[device_];
  if (--dp.plans) return;
  // Last plan on the device: give everything back. A destructor cannot report errors.
  dp.threshold = 0;
  cudaMemPoolSetAttribute(dp.pool, cudaMemPoolAttrReleaseThreshold, &dp.threshold);
  cudaMemPoolTrimTo(dp.pool, 0);
}

void cufinufft::exec_pool_lease::grow(std::size_t bytes) {
  std::lock_guard<std::mutex> lock(exec_pools_mutex());
  raise_threshold(exec_pools()[device_], bytes);
}

cudaMemPool_t cufinufft::exec_pool(int device) {
  std::lock_guard<std::mutex> lock(exec_pools_mutex());
  const auto it = exec_pools().find(device);
  return it == exec_pools().end() ? nullptr : it->second.pool;
}

// Emit the no-memory-pool warning below at most once per process. Shared by both
// precisions on purpose: a static local in the (templated) constructor would give
// float and double a flag each, and warn twice.
static bool warned_pools = false;

template<typename T>
void cufinufft_plan_t<T>::setup_spreadinterp()
// Initializes spreader kernel params in this->spopts from this->tol,
// this->opts.upsampfac, and this->opts.gpu_kerevalmeth (0:exp(sqrt()),
// 1: Horner ppval). Mirrors CPU FINUFFT_PLAN_T<TF>::setup_spreadinterp().
// Warns on stderr when tol was clamped up to eps_mach.
// Throws finufft::exception on hard error.
// As of v2.5 no longer sets ES_c, ES_halfwidth, since absent from spopts.
// To do: *** update this to CPU v2.5 kernel choice, coeffs, params...
{
  using finufft::common::MAX_NSPREAD;
  using finufft::common::PI;
  T eps                      = tol;
  const T upsampfac          = T(opts.upsampfac);
  const int kerevalmeth      = opts.gpu_kerevalmeth;
  const int debug            = opts.debug;
  const int spreadinterponly = opts.gpu_spreadinterponly;

  if (upsampfac != 2.0 && upsampfac != 1.25) { // nonstandard sigma
    if (kerevalmeth == 1) {
      fprintf(
          stderr,
          "[%s] error: nonstandard upsampfac=%.3g cannot be handled by kerevalmeth=1\n",
          __func__, upsampfac);
      throw finufft::exception(FINUFFT_ERR_HORNER_WRONG_BETA);
    }
    if (upsampfac <= 1.0) { // no digits would result, ns infinite
      fprintf(stderr, "[%s] error: upsampfac=%.3g\n", __func__, upsampfac);
      throw finufft::exception(FINUFFT_ERR_UPSAMPFAC_TOO_SMALL);
    }
    // calling routine must abort on above errors, since spopts is garbage!
    if (!spreadinterponly && upsampfac > 4.0)
      fprintf(stderr, "[%s] warning: upsampfac=%.3g is too large to be beneficial!\n",
              __func__, upsampfac);
  }

  // defaults... (user can change after this function called)
  spopts.spread_direction = 0; // user should always set to 1 or 2 as desired
  spopts.upsampfac        = upsampfac;

  // as in FINUFFT v2.0, allow too-small-eps by truncating to eps_mach...
  constexpr T EPSILON = std::numeric_limits<T>::epsilon();
  if (eps < EPSILON) {
    fprintf(stderr, "[%s]: warning, increasing tol=%.3g to eps_mach=%.3g.\n", __func__,
            (double)eps, (double)EPSILON);
    eps = EPSILON;
  }

  // Set kernel width w (aka ns) and ES kernel beta parameter, in spopts...
  // To do: *** unify with new CPU kernel logic/coeffs of v2.5.
  int ns = std::ceil(-log10(eps / (T)10.0)); // 1 digit per power of ten
  if (upsampfac != 2.0)                      // override ns for custom sigma
    ns = std::ceil(-log(eps) / (T(PI) * sqrt(1 - 1 / upsampfac))); // formula,
                                                                   // gamma=1
  ns = std::max(2, ns);   // we don't have ns=1 version yet
  if (ns > MAX_NSPREAD<T>) { // clip to match allocated arrays
    fprintf(stderr,
            "[%s] warning: at upsampfac=%.3g, tol=%.3g would need kernel width ns=%d; "
            "clipping to max %d.\n",
            __func__, upsampfac, (double)eps, ns, MAX_NSPREAD<T>);
    ns = MAX_NSPREAD<T>;
  }
  spopts.nspread = ns;

  T betaoverns = 2.30;            // gives decent betas for default sigma=2.0
  if (ns == 2) betaoverns = 2.20; // some small-width tweaks...
  if (ns == 3) betaoverns = 2.26;
  if (ns == 4) betaoverns = 2.38;
  if (upsampfac != 2.0) { // again, override beta for custom sigma
    T gamma    = 0.97;    // must match devel/gen_all_horner_C_code.m
    betaoverns = gamma * T(PI) * (1 - 1 / (2 * upsampfac));
  }
  spopts.beta = betaoverns * (T)ns; // set the kernel beta (shape) parameter
  if (debug)
    printf("[%s] (kerevalmeth=%d) eps=%.3g sigma=%.3g: chose ns=%d beta=%.3g\n", __func__,
           kerevalmeth, (double)eps, (double)upsampfac, ns, spopts.beta);
}
template void cufinufft_plan_t<float>::setup_spreadinterp();
template void cufinufft_plan_t<double>::setup_spreadinterp();

template<typename T>
std::tuple<std::int64_t, T, T> cufinufft_plan_t<T>::set_nhg_type3(T S, T X) const
// Choose nf, h, gam given source half-width S and freq half-width X, using this plan's
// opts/spopts. Shares finufft::common::nhg_type3 with the CPU set_nhg_type3.
{
  const auto [nf, h, gam] =
      finufft::common::nhg_type3(opts.upsampfac, X, S, spopts.nspread, MAX_NF);
  return std::make_tuple(nf, T(h), T(gam));
}
template std::tuple<std::int64_t, float, float> cufinufft_plan_t<float>::set_nhg_type3(
    float, float) const;
template std::tuple<std::int64_t, double, double> cufinufft_plan_t<double>::set_nhg_type3(
    double, double) const;

template<typename T> void cufinufft_plan_t<T>::allocate_subprob_state() {
  cuda::std::array<int, 3> binsizes{opts.gpu_binsizex, opts.gpu_binsizey,
                                    opts.gpu_binsizez};
  using cufinufft::spreadinterp::get_nbins;
  using cufinufft::spreadinterp::nbins_total;
  // one int64 count feeds the resizes; every downstream bin index is int
  const std::int64_t numbins = nbins_total(get_nbins<3>(nf123, binsizes));

  switch (opts.gpu_method) {
  case 1: {
    if (opts.gpu_sort) {
      resize_discard(binsize, numbins);
      resize_discard(binstartpts, numbins);
    }
  } break;
  case 2:
  case 3: {
    resize_discard(numsubprob, numbins);
    resize_discard(binsize, numbins);
    resize_discard(binstartpts, numbins);
    resize_discard(subprobstartpts, numbins + 1);
  } break;
  case 4: {
    if (dim != 3) {
      std::cerr << "err: invalid method " << std::endl;
      throw finufft::exception(FINUFFT_ERR_METHOD_NOTVALID);
    }
    cuda::std::array<int, 3> obinsizes{opts.gpu_obinsizex, opts.gpu_obinsizey,
                                       opts.gpu_obinsizez};
    int numobins_tot = 1, numbins_tot = 1;
    for (int idim = 0; idim < dim; ++idim) {
      const int numobins = (int)ceil((T)nf123[idim] / obinsizes[idim]);
      numobins_tot *= numobins;
      const int binsperobin = obinsizes[idim] / binsizes[idim];
      numbins_tot *= numobins * (binsperobin + 2);
    }

    resize_discard(numsubprob, numobins_tot);
    resize_discard(binsize, numbins_tot);
    resize_discard(binstartpts, numbins_tot + 1);
    resize_discard(subprobstartpts, numobins_tot + 1);
  } break;
  default:
    std::cerr << "[allocate] error: invalid method\n";
    throw finufft::exception(FINUFFT_ERR_METHOD_NOTVALID);
  }
  if (!opts.gpu_spreadinterponly)
    for (int idim = 0; idim < dim; ++idim)
      resize_discard(fwkerhalf[idim], nf123[idim] / 2 + 1);
}
template void cufinufft_plan_t<float>::allocate_subprob_state();
template void cufinufft_plan_t<double>::allocate_subprob_state();

template<typename T> void cufinufft_plan_t<T>::allocate_nupts() {
  size_t newsize_sortidx  = 0;
  size_t newsize_idxnupts = 0;

  switch (opts.gpu_method) {
  case 1: {
    if (opts.gpu_sort) {
      // bin = nf leaves one bin; do_indexSort then takes the identity path and
      // sortidx is never touched — skip its M-sized allocation.
      using cufinufft::spreadinterp::get_nbins;
      using cufinufft::spreadinterp::nbins_total;
      const cuda::std::array<int, 3> bs{opts.gpu_binsizex, opts.gpu_binsizey,
                                        opts.gpu_binsizez};
      if (nbins_total(get_nbins<3>(nf123, bs)) > 1) newsize_sortidx = M;
    }
    newsize_idxnupts = M;
  } break;
  case 2:
  case 3: {
    newsize_sortidx  = M;
    newsize_idxnupts = M;
  } break;
  case 4: {
    if (dim != 3) {
      std::cerr << "err: invalid method " << std::endl;
      throw finufft::exception(FINUFFT_ERR_METHOD_NOTVALID);
    }
    newsize_sortidx = M;
  } break;
  default:
    std::cerr << "[allocate_nupts] error: invalid method\n";
    throw finufft::exception(FINUFFT_ERR_METHOD_NOTVALID);
  }

  resize_discard(sortidx, newsize_sortidx);
  resize_discard(idxnupts, newsize_idxnupts);
}
template void cufinufft_plan_t<float>::allocate_nupts();
template void cufinufft_plan_t<double>::allocate_nupts();

template<typename T>
cufinufft_plan_t<T>::cufinufft_plan_t(int type_, int dim_, const int *nmodes, int iflag_,
                                      int ntransf_, T tol_, const cufinufft_opts &opts_)
    : opts(opts_), gpu(GpuCapabilities::query(opts_.gpu_device_id)), tol(tol_),
      type(type_), dim(dim_), ntransf(ntransf_), iflag(iflag_ >= 0 ? 1 : -1) {
  /*
      "plan" stage (in single or double precision).
          See ../docs/cppdoc.md for main user-facing documentation.
          Note that *d_plan_ptr in the args list was called simply *plan there.
          This is the remaining dev-facing doc:

  This performs:
          (0) creating a new plan struct (d_plan), a pointer to which is passed
              back by writing that pointer into *d_plan_ptr.
          (1) set up the spread option, d_plan.spopts.
          (2) calculate the correction factor on cpu, copy the value from cpu to
              gpu
          (3) allocate gpu arrays with size determined by number of fourier modes
              and method related options that had been set in d_plan.opts
          (4) call cufftPlanMany and save the cufft plan inside cufinufft plan
          Variables and arrays inside the plan struct are set and allocated.

      Melody Shih 07/25/19. Use-facing moved to markdown, Barnett 2/16/21.
      Marco Barbone 07/26/24. Using SM when shared memory available is enough.
  */
  using namespace cufinufft::common;
  using namespace finufft::common;

  // As in setpts/execute: everything below (cufftPlanMany, the fseries kernel, the
  // plain-allocator thrust vectors) binds to the *current* device, not to
  // opts.gpu_device_id, so the plan must be built with that device current.
  DeviceSwitcher switcher(opts.gpu_device_id);

  if (type < 1 || type > 3) {
    fprintf(stderr, "[%s] Invalid type (%d): should be 1, 2, or 3.\n", __func__, type);
    throw finufft::exception(FINUFFT_ERR_TYPE_NOTVALID);
  }
  if (ntransf < 1) {
    fprintf(stderr, "[%s] Invalid ntransf (%d): should be at least 1.\n", __func__,
            ntransf);
    throw finufft::exception(FINUFFT_ERR_NTRANS_NOTVALID);
  }
  if (opts.gpu_maxbatchsize < 0) {
    fprintf(stderr, "[%s] Invalid gpu_maxbatchsize (%d): should be 0 (auto) or > 0.\n",
            __func__, opts.gpu_maxbatchsize);
    throw finufft::exception(FINUFFT_ERR_INVALID_ARGUMENT);
  }
  // gpu_maxsubprobsize divides the subprob counts
  if (opts.gpu_maxsubprobsize < 1) {
    fprintf(stderr, "[%s] Invalid gpu_maxsubprobsize (%d): should be at least 1.\n",
            __func__, opts.gpu_maxsubprobsize);
    throw finufft::exception(FINUFFT_ERR_INVALID_ARGUMENT);
  }
  if (opts.gpu_method < 0 || opts.gpu_method > 4) {
    fprintf(stderr, "[%s] Invalid gpu_method (%d): should be 0 to 4.\n", __func__,
            opts.gpu_method);
    throw finufft::exception(FINUFFT_ERR_METHOD_NOTVALID);
  }
  for (const int bs : {opts.gpu_binsizex, opts.gpu_binsizey, opts.gpu_binsizez,
                       opts.gpu_obinsizex, opts.gpu_obinsizey, opts.gpu_obinsizez})
    if (bs < 0) {
      fprintf(stderr, "[%s] Invalid gpu bin size (%d): should be 0 (auto) or > 0.\n",
              __func__, bs);
      throw finufft::exception(FINUFFT_ERR_BINSIZE_NOTVALID);
    }

  if (!warned_pools && !gpu.memory_pools_supported && opts.gpu_stream != nullptr) {
    fprintf(stderr,
            "[cufinufft] Warning: cudaMallocAsync not supported on this device. Use of "
            "CUDA streams may not perform optimally.\n");
    warned_pools = true;
  }

  // set nf1, nf2, nf3 to 1 for type 3, type 1, type 2 will overwrite this
  nf123 = {1, 1, 1};
  opts.gpu_np = opts.gpu_method == 3 ? opts.gpu_np : 0;

  if (type != 3) {
    mstu = {nmodes[0], nmodes[1], nmodes[2]};
    if (opts.debug) {
      printf("[cufinufft] (ms,mt,mu): %d %d %d\n", mstu[0], mstu[1], mstu[2]);
    }
  } else { // type 3 turns its outer type 1 into spreading-only
    opts.gpu_spreadinterponly = 1;
  }

  stream = (cudaStream_t)opts.gpu_stream;

  // simple check to use upsampfac=1.25 if tol is big
  // FIXME: since cufft is really fast we should use 1.25 only if we run out of vram
  if (opts.upsampfac == 0.0) {         // indicates auto-choose
    opts.upsampfac = 2.0;              // default, and need for tol small
    if (tol >= (T)1E-9 && type == 3) { // the tol sigma=5/4 can reach
      opts.upsampfac = 1.25;
    }
    if (opts.debug) {
      printf("[cufinufft] upsampfac automatically set to %.3g\n", opts.upsampfac);
    }
  }
  /* Setup Spreader */
  setup_spreadinterp();

  spopts.spread_direction = type;

  if (opts.debug) {
    // print the spreader options
    printf("[cufinufft] spreader options:\n");
    printf("[cufinufft] nspread: %d\n", spopts.nspread);
  }
  {
    /* Automatically set GPU method. */
    const bool auto_method = opts.gpu_method == 0;
    if (auto_method) {
      // Default to method 2 (SM) for type 1/3, otherwise method 1 (GM).
      opts.gpu_method = (type == 1 || type == 3) ? 2 : 1;
    }
    try {
      cufinufft_setup_binsize<T>(gpu, type, spopts.nspread, dim, mstu.data(), &opts);
    } catch (const std::runtime_error &e) {
      if (auto_method) {
        // Auto-selection of SM failed, fall back to GM and try again.
        opts.gpu_method = 1;
        cufinufft_setup_binsize<T>(gpu, type, spopts.nspread, dim, mstu.data(), &opts);
      } else {
        // User-specified method failed, or the fallback GM method failed.
        fprintf(stderr, "%s, method %d\n", e.what(), opts.gpu_method);
        throw finufft::exception(FINUFFT_ERR_INSUFFICIENT_SHMEM);
      }
    }
    THROW_IF_CUDA_ERROR();
  }

  // dynamically request the maximum amount of shared memory available
  // for the spreader

  if (type == 1 || type == 2) {
    // int64: set_nf_type12's ceil(upsampfac*ms) can itself exceed CUFINUFFT_BIGINT
    // (int32) for a single large dimension, so nf123 must stay wide until the MAX_NF
    // check below.
    cuda::std::array<std::int64_t, 3> nf123_wide{1, 1, 1};
    if (opts.gpu_spreadinterponly) {
      // spread/interp grid is precisely the user "mode" sizes, no upsampling.
      for (int idim = 0; idim < dim; ++idim) {
        // 0 is a valid input, but we need to clamp to 1
        // otherwise we get a zero-sized array allocation and a segfault later
        nf123_wide[idim] = std::max<std::int64_t>(mstu[idim], 1);
      }
      if (opts.debug) {
        printf("[cufinufft] spreadinterponly mode: (nf1,nf2,nf3) = (%lld, %lld, %lld)\n",
               (long long)nf123_wide[0], (long long)nf123_wide[1],
               (long long)nf123_wide[2]);
      }
    } else { // usual NUFFT with fine grid using upsampling
      std::array<int, 3> obinsize{opts.gpu_obinsizex, opts.gpu_obinsizey,
                                  opts.gpu_obinsizez};
      for (int idim = 0; idim < dim; ++idim)
        set_nf_type12(mstu[idim], &nf123_wide[idim], obinsize[idim]);
      if (opts.debug)
        printf("[cufinufft] (nf1,nf2,nf3) = (%lld, %lld, %lld)\n",
               (long long)nf123_wide[0], (long long)nf123_wide[1],
               (long long)nf123_wide[2]);
    }
    // Checked multiply: the int64 product can overflow before a MAX_NF comparison
    // (2^22 * 2^22 * 2^20 = 2^64), so reject each factor past MAX_NF / product.
    const auto nf_wide = cufinufft::spreadinterp::nf_product_checked(nf123_wide, dim);
    // Safe to narrow now: nf_wide <= MAX_NF and every factor is positive, so each one is.
    for (int idim = 0; idim < dim; ++idim)
      nf123[idim] = CUFINUFFT_BIGINT(nf123_wide[idim]);
    nf        = CUFINUFFT_BIGINT(nf_wide);

    // The choice is L2-aware, so it waits for nf; type 3 stays 0 here and is resolved in
    // setpts, which owns the allocation it bounds (#846).
    batchsize = choose_batchsize<T>(gpu, opts, ntransf, nf);
    // fwBatch is nf*batchsize; spreadinterponly allocates no fwBatch (it spreads into
    // the user array one transform at a time), so the cap applies to the allocating path.
    if (!opts.gpu_spreadinterponly && batchsize > MAX_NF / nf_wide) {
      fprintf(stderr,
              "[%s] fwBatch would be bigger than MAX_NF, not attempting malloc!\n",
              __func__);
      throw finufft::exception(FINUFFT_ERR_MAXNALLOC);
    }
    if (opts.debug)
      printf("[cufinufft] batchsize=%d (nf=%d ntransf=%d maxbatchsize=%d)\n", batchsize,
             nf, ntransf, opts.gpu_maxbatchsize);

    allocate_subprob_state();

    // We don't need any cuFFT plans or kernel values if we are only spreading /
    // interpolating
    if (!opts.gpu_spreadinterponly) {
      int n[3];
      int ntot = 1;
      for (int idim = 0; idim < dim; ++idim) {
        n[idim] = int(nf123[dim - idim - 1]);
        ntot *= n[idim];
      }
      fftplan.set_device_id(opts.gpu_device_id);
      cufftResult_t cufft_status = cufftCreate(fftplan.for_creation());
      if (cufft_status != CUFFT_SUCCESS)
        throw cufinufft::cufft_exception(cufft_status, "cufftCreate");
      // Without memory pools, execute would cudaMalloc the work area every time: let
      // cuFFT keep its own instead.
      if (gpu.memory_pools_supported) {
        cufft_status = cufftSetAutoAllocation(fftplan.get(), 0);
        if (cufft_status != CUFFT_SUCCESS)
          throw cufinufft::cufft_exception(cufft_status, "cufftSetAutoAllocation");
      }
      std::size_t worksize = 0;
      cufft_status = cufftMakePlanMany(fftplan.get(), dim, n, n, 1, ntot, n, 1, ntot,
                                       cufft_type<T>(), batchsize, &worksize);
      if (cufft_status != CUFFT_SUCCESS)
        throw cufinufft::cufft_exception(cufft_status, "cufftMakePlanMany");
      cufftSetStream(fftplan.get(), stream);
      if (opts.debug) printf("[cufinufft] cuFFT work area: %zu bytes\n", worksize);
      if (gpu.memory_pools_supported) {
        fft_worksize = worksize;
        exec_lease.emplace(opts.gpu_device_id,
                           cufinufft::exec_pool_bytes(
                               std::size_t(nf) * batchsize * sizeof(cuda_complex<T>)) +
                               cufinufft::exec_pool_bytes(fft_worksize));
      }

      // compute up to 3 * NQUAD precomputed values on CPU
      T fseries_precomp_phase[3 * MAX_NQUAD];
      T fseries_precomp_f[3 * MAX_NQUAD];
      gpu_scratch<T> d_fseries_precomp_phase(3 * MAX_NQUAD, alloc);
      gpu_scratch<T> d_fseries_precomp_f(3 * MAX_NQUAD, alloc);
      for (int idim = 0; idim < dim; ++idim)
        precompute_fseries_nodes(nf123[idim], fseries_precomp_f + idim * MAX_NQUAD,
                                 fseries_precomp_phase + idim * MAX_NQUAD);
      // copy the precomputed data to the device
      checkCudaErrors(
          cudaMemcpyAsync(d_fseries_precomp_phase.data(), fseries_precomp_phase,
                          sizeof(fseries_precomp_phase), cudaMemcpyHostToDevice, stream));
      checkCudaErrors(
          cudaMemcpyAsync(d_fseries_precomp_f.data(), fseries_precomp_f,
                          sizeof(fseries_precomp_f), cudaMemcpyHostToDevice, stream));
      // the full fseries is done on the GPU here
      fseries_kernel_compute(dim, nf123, d_fseries_precomp_f.data(),
                             d_fseries_precomp_phase.data(), fwkerhalf, spopts.nspread,
                             stream);
    }
  }
}

template cufinufft_plan_t<float>::cufinufft_plan_t(int type_, int dim_, const int *nmodes,
                                                   int iflag_, int ntransf_, float tol_,
                                                   const cufinufft_opts &opts_);
template cufinufft_plan_t<double>::cufinufft_plan_t(
    int type_, int dim_, const int *nmodes, int iflag_, int ntransf_, double tol_,
    const cufinufft_opts &opts_);
