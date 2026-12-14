#!/bin/bash

# Write src/cuda/cuda_hip.h, the CUDA-to-HIP name map of the FINUFFT_GPU=HIP
# build. It passes every identifier of the sources through hipify-perl (ROCm's
# hipify-clang package) and maps each one hipify renames. Run it from the
# repository root after adding a CUDA call; the HIP build fails on a name the
# header does not map.
set -euo pipefail
export LC_ALL=C

out=src/cuda/cuda_hip.h
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

grep -rhowE --exclude="$(basename $out)" '[A-Za-z_][A-Za-z0-9_]*' \
	include src test perftest examples | sort -u >"$tmp/cuda"
# hipify-perl puts a hip_runtime.h include before CUDA-looking input; drop it
# so the lines pair up again.
hipify-perl "$tmp/cuda" 2>/dev/null | sed '1{/^#include "hip\/hip_runtime.h"$/d}' >"$tmp/hip"
[ "$(wc -l <"$tmp/cuda")" -eq "$(wc -l <"$tmp/hip")" ]

{
	cat <<'EOF'
// Generated with tools/gen_cuda_hip.sh from the repository root; do not edit.
// The CUDA names cufinufft uses, mapped to HIP by hipify-perl. In a
// FINUFFT_GPU=HIP build, each CUDA header the sources include (cuda_runtime.h,
// cufft.h, ...) is a generated header that includes this one
// (cmake/hip_setup.cmake), so the CUDA sources compile unchanged.
// clang-format off
#ifndef CUFINUFFT_CUDA_HIP_H
#define CUFINUFFT_CUDA_HIP_H

#include <hip/hip_complex.h>
#include <hip/hip_runtime.h>
#include <hipfft/hipfft.h>

EOF
	# Names starting with __ are compiler macros (__CUDACC__): defining them
	# would change which code compiles.
	paste -d' ' "$tmp/cuda" "$tmp/hip" | awk '$1 != $2 && $1 !~ /^__/ { print "#define " $1 " " $2 }'
	cat <<'EOF'

// HIP has no block-scoped atomics; device scope is stronger, so still correct.
#define atomicAdd_block atomicAdd

#ifdef __cplusplus
// libcu++ is CUDA-only. clang compiles constexpr functions for the device in
// HIP mode, so std::array and std::tuple serve in device code.
#include <array>
#include <tuple>
namespace cuda {
namespace std = ::std;
}
#endif

#endif
EOF
} >"$out"
