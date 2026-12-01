// Execute scratch comes from a per-device pool shared by plans: it must stay reserved
// across executes and synchronizations (no growth, no release), survive a type 3
// setpts that replaces the inner plan, and be released by cufinufft_exec_pool_trim
// and once all plans are destroyed.

#include <cstdint>
#include <cstdio>
#include <random>

#include <cufinufft.h>
#include <cufinufft/cufinufft_plan_t.hpp>

#include <thrust/complex.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

static std::size_t reserved() {
  const cudaMemPool_t pool = cufinufft::exec_pool(0);
  if (!pool) return 0;
  std::uint64_t r = 0;
  cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &r);
  return r;
}

#define CHECK(cond)                                         \
  do {                                                      \
    if (!(cond)) {                                          \
      std::printf("FAILED line %d: %s\n", __LINE__, #cond); \
      return 1;                                             \
    }                                                       \
  } while (0)

int main() {
  int pools = 0;
  cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, 0);
  if (!pools) {
    std::printf("no memory pool support, skipping\n");
    return 0;
  }
  CHECK(!cufinufft_exec_pool_trim(0)); // no plan yet: nothing to release

  const int M = 100000, n = 64;
  std::mt19937 rng(0);
  std::uniform_real_distribution<float> u(-3.14159f, 3.14159f), w(-32.f, 32.f);
  thrust::host_vector<float> x(M), y(M), z(M), s(M), t(M), v(M);
  thrust::host_vector<thrust::complex<float>> c(M);
  for (int j = 0; j < M; ++j) {
    x[j] = u(rng), y[j] = u(rng), z[j] = u(rng);
    s[j] = w(rng), t[j] = w(rng), v[j] = w(rng);
    c[j] = thrust::complex<float>(u(rng), u(rng));
  }
  thrust::device_vector<float> d_x(x), d_y(y), d_z(z), d_s(s), d_t(t), d_v(v);
  thrust::device_vector<thrust::complex<float>> d_c(c), d_f(std::size_t(n) * n * n),
      d_f3(M);
  auto *cc               = (cuFloatComplex *)d_c.data().get();
  auto *ff               = (cuFloatComplex *)d_f.data().get();
  auto *ff3              = (cuFloatComplex *)d_f3.data().get();

  const int64_t modes[3] = {n, n, n};
  const auto pts3        = [&](cufinufftf_plan p) {
    return cufinufftf_setpts(p, M, d_x.data().get(), d_y.data().get(), d_z.data().get(),
                             M, d_s.data().get(), d_t.data().get(), d_v.data().get());
  };

  // Type 3 alone: a new setpts replaces the inner plan without releasing the scratch.
  cufinufftf_plan t3;
  CHECK(!cufinufftf_makeplan(3, 3, modes, 1, 1, 1e-5f, &t3, nullptr));
  CHECK(!pts3(t3));
  CHECK(!cufinufftf_execute(t3, cc, ff3));
  cudaDeviceSynchronize();
  const std::size_t r3 = reserved();
  std::printf("type 3: %zu MiB reserved\n", r3 >> 20);
  CHECK(r3 > 0);
  CHECK(!pts3(t3));
  CHECK(reserved() == r3);
  CHECK(!cufinufftf_destroy(t3));
  CHECK(reserved() == 0);

  // Types 1 and 2 share the scratch, which outlives synchronizations.
  cufinufftf_plan t1, t2;
  CHECK(!cufinufftf_makeplan(1, 3, modes, 1, 1, 1e-5f, &t1, nullptr));
  CHECK(!cufinufftf_makeplan(2, 3, modes, -1, 1, 1e-5f, &t2, nullptr));
  for (auto p : {t1, t2})
    CHECK(!cufinufftf_setpts(p, M, d_x.data().get(), d_y.data().get(), d_z.data().get(),
                             0, nullptr, nullptr, nullptr));
  CHECK(!cufinufftf_execute(t1, cc, ff));
  CHECK(!cufinufftf_execute(t2, cc, ff));
  cudaDeviceSynchronize();
  const std::size_t grid =
      std::size_t(2 * n) * (2 * n) * (2 * n) * sizeof(cuFloatComplex);
  const std::size_t r12 = reserved();
  std::printf("types 1+2: %zu MiB reserved (fine grid %zu MiB)\n", r12 >> 20, grid >> 20);
  CHECK(r12 >= grid);
  CHECK(!cufinufftf_execute(t1, cc, ff));
  CHECK(!cufinufftf_execute(t2, cc, ff));
  cudaDeviceSynchronize();
  CHECK(reserved() == r12);

  // Trimming releases it with the plans alive; the next execute reserves it again.
  CHECK(!cufinufft_exec_pool_trim(0));
  CHECK(reserved() == 0);
  CHECK(!cufinufftf_execute(t2, cc, ff));
  cudaDeviceSynchronize();
  CHECK(reserved() == r12);

  CHECK(!cufinufftf_destroy(t1));
  CHECK(reserved() > 0); // t2 still holds the threshold
  CHECK(!cufinufftf_destroy(t2));
  std::printf("after destroy: %zu MiB reserved\n", reserved() >> 20);
  CHECK(reserved() == 0);
  std::printf("PASSED\n");
  return 0;
}
