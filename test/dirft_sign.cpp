#include "utils/dirft1d.hpp"
#include "utils/dirft2d.hpp"
#include "utils/dirft3d.hpp"

#include <complex>
#include <cstdio>

using Complex = std::complex<double>;

static bool check(const char *name, int iflag, Complex actual, Complex expected) {
  const double error = std::abs(actual - expected);
  if (error < 1e-12) return true;
  std::fprintf(stderr, "%s: iflag=%d, absolute error=%.3g\n", name, iflag, error);
  return false;
}

int main() {
  const double x[] = {0.3}, y[] = {-0.7}, z[] = {1.1};
  const double target[]    = {1.0};
  const Complex strength[] = {{0.4, -0.8}};
  const int flags[]        = {-2, -1, 0, 1, 2};
  constexpr int modes      = 3;
  Complex coefficients1[3] = {}, coefficients2[9] = {}, coefficients3[27] = {};
  coefficients1[2] = coefficients2[8] = coefficients3[26] = strength[0];
  Complex output[27];
  bool ok = true;

  for (int iflag : flags) {
    // With modes -1, 0, +1 on each axis, the last output selects (+1, ...).
    // A single active mode at the same index gives the same phase for type 2.
    // Type 3 selects the same phase with a target coordinate of 1 on each axis.
    const Complex i{0.0, iflag < 0 ? -1.0 : 1.0};
    const Complex expected1 = strength[0] * std::exp(i * x[0]);
    const Complex expected2 = strength[0] * std::exp(i * (x[0] + y[0]));
    const Complex expected3 = strength[0] * std::exp(i * (x[0] + y[0] + z[0]));

    dirft1d1(1, x, strength, iflag, modes, output);
    ok &= check("dirft1d1", iflag, output[2], expected1);
    dirft2d1(1, x, y, strength, iflag, modes, modes, output);
    ok &= check("dirft2d1", iflag, output[8], expected2);
    dirft3d1(1, x, y, z, strength, iflag, modes, modes, modes, output);
    ok &= check("dirft3d1", iflag, output[26], expected3);

    dirft1d2(1, x, output, iflag, modes, coefficients1);
    ok &= check("dirft1d2", iflag, output[0], expected1);
    dirft2d2(1, x, y, output, iflag, modes, modes, coefficients2);
    ok &= check("dirft2d2", iflag, output[0], expected2);
    dirft3d2(1, x, y, z, output, iflag, modes, modes, modes, coefficients3);
    ok &= check("dirft3d2", iflag, output[0], expected3);

    dirft1d3(1, x, strength, iflag, 1, target, output);
    ok &= check("dirft1d3", iflag, output[0], expected1);
    dirft2d3(1, x, y, strength, iflag, 1, target, target, output);
    ok &= check("dirft2d3", iflag, output[0], expected2);
    dirft3d3(1, x, y, z, strength, iflag, 1, target, target, target, output);
    ok &= check("dirft3d3", iflag, output[0], expected3);
  }
  return ok ? 0 : 1;
}
