#!/bin/bash

# Build cufinufft with FINUFFT_GPU=HIP for the AMD card the pod holds, then run
# its tests there. The device listing comes first: it shows whether this user
# can open the card when rocminfo cannot.
set -euxo pipefail

hipconfig --version
id
ls -l /dev/kfd /dev/dri
rocminfo | grep -E 'Marketing Name|gfx'
arch=$(rocminfo | grep -o 'gfx[0-9a-f]*' | sed -n 1p)
test -n "$arch"
cmake -G Ninja -B build . -DFINUFFT_GPU=HIP \
	-DFINUFFT_USE_CPU=OFF \
	-DFINUFFT_BUILD_TESTS=ON \
	-DFINUFFT_BUILD_EXAMPLES=ON \
	-DCMAKE_HIP_ARCHITECTURES="$arch" \
	-DBUILD_TESTING=ON \
	-DFINUFFT_STATIC_LINKING=OFF
cmake --build build -j "${PARALLEL:-8}"
ctest --test-dir build --output-on-failure --no-tests=error
