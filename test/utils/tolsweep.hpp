/* test/utils/tolsweep.hpp: the test problems, slack factors, error floors and error
   metric shared by test/tolsweep.cpp (CPU) and test/cuda/cutolsweep.cu (GPU), so the
   two libraries are held to one standard.
*/
#ifndef FINUFFT_TEST_UTILS_TOLSWEEP_HPP
#define FINUFFT_TEST_UTILS_TOLSWEEP_HPP

#include <array>
#include <cstdint>
#include <type_traits>

#include "dirft1d.hpp"
#include "dirft2d.hpp"
#include "dirft3d.hpp"
#include "norms.hpp"

namespace tolsweep {

inline constexpr std::int64_t M = 500; // # sources (balance runtime vs rand-averaging)
inline constexpr int isign      = +1;

// N vectors to test: first triplet is for dim=1, then for dim=2, etc...
// Nmax is subtle, roughly in [50,200], due to misleading effects at both extremes
// (see discussion in tolsweeptest.m). For 2D, 3D seek Ntot <2e3 to reduce runtime.
inline constexpr std::array<std::array<std::int64_t, 3>, 3> Nm_alldims = {
    {{50, 1, 1}, {25, 40, 1}, {10, 11, 12}}};

// tunable slack parameters for each type
// to-do: make per dimension (slack could grow slightly per dim)
inline constexpr double tolslack[3] = {4.0, 4.0, 5.0};

// Error floor for each dim at upsampfac sigma. sigma = 0 (the auto selector) and 2.0
// share the floors near eps_mach. sigma 1.25 has larger floors; they are also an upper
// bound for any sigma between 1.25 and 2.0.
template<typename FLT> double errfloor(double sigma, int dim) {
  constexpr double floor_f[2][3] = {{2e-5, 2e-5, 1e-5}, {1e-4, 1e-4, 2e-4}};
  constexpr double floor_d[2][3] = {{3e-14, 3e-14, 3e-14}, {1e-9, 2e-9, 3e-8}};
  const int low                  = sigma > 0.0 && sigma < 2.0; // 0 = auto selector
  return std::is_same_v<FLT, float> ? floor_f[low][dim - 1] : floor_d[low][dim - 1];
}

// Does the relevant (of nine) direct "exact" evals, and returns the relative l2 error
// of the tested answer: c against ce for type 2, F against Fe for types 1 and 3.
// Nm is the 3-el array of mode sizes; N its product (# freq-pts for type 3).
template<typename BIGINT, typename RArr, typename CArr>
double relerr(int dim, int type, BIGINT M, const RArr &x, const RArr &y, const RArr &z,
              const CArr &c, CArr &ce, const BIGINT *Nm, BIGINT N, const RArr &X,
              const RArr &Y, const RArr &Z, const CArr &F, CArr &Fe) {
  if (dim == 1)
    if (type == 1)
      dirft1d1<BIGINT>(M, x, c, isign, Nm[0], Fe);    // exact ans written into Fe
    else if (type == 2)
      dirft1d2<BIGINT>(M, x, ce, isign, Nm[0], F);    // exact ans written into ce
    else
      dirft1d3<BIGINT>(M, x, c, isign, Nm[0], X, Fe); // exact ans written into Fe
  else if (dim == 2)
    if (type == 1)
      dirft2d1<BIGINT>(M, x, y, c, isign, Nm[0], Nm[1], Fe);
    else if (type == 2)
      dirft2d2<BIGINT>(M, x, y, ce, isign, Nm[0], Nm[1], F);
    else
      dirft2d3<BIGINT>(M, x, y, c, isign, N, X, Y, Fe);
  else // dim=3
    if (type == 1)
      dirft3d1<BIGINT>(M, x, y, z, c, isign, Nm[0], Nm[1], Nm[2], Fe);
    else if (type == 2)
      dirft3d2<BIGINT>(M, x, y, z, ce, isign, Nm[0], Nm[1], Nm[2], F);
    else
      dirft3d3<BIGINT>(M, x, y, z, c, isign, N, X, Y, Z, Fe);

  if (type == 2) return relerrtwonorm<BIGINT>(M, ce, c); // ||ce-c||/||ce|| so ce 1st
  return relerrtwonorm<BIGINT>(N, Fe, F);
}

} // namespace tolsweep

#endif
