#!/bin/bash

# FINUFFT_DISPATCH check. Build once, then at each ISA level run a tier probe and the
# test suite under an emulator that models a CPU of that level: Intel SDE on x86-64,
# qemu-aarch64 on AArch64. The emulator stops at the first instruction the modeled CPU
# lacks, so a pass shows that each level runs its own tier and no wider code.
# The emulator must be on PATH (tools/finufft/docker/Dockerfile-dispatch installs SDE).
# Arguments go to the CMake configure (a cross toolchain, for example).
set -euo pipefail
# The control crashes on purpose; qemu-user would write a core file into the cwd.
ulimit -c 0

build=${BUILD_DIR:-build-dispatch}
arch=${ARCH:-$(uname -m)}
# Each level: name|emulator command|the xsimd arch and width that its plans must print.
case $arch in
x86_64)
	levels=('v1|sde64 -p4p --|sse2 128-bit' 'v3|sde64 -hsw --|fma3+avx2 256-bit'
		'v4|sde64 -skx --|avx512bw 512-bit')
	control_flags=-march=x86-64-v3
	;;
aarch64)
	# sve<N> runs only at an N-bit vector length; 128 bits takes the NEON floor.
	levels=('neon|qemu-aarch64 -cpu max,sve=off|arm64+neon 128-bit'
		'sve128|qemu-aarch64 -cpu max,sve-default-vector-length=16|arm64+neon 128-bit'
		'sve256|qemu-aarch64 -cpu max,sve-default-vector-length=32|arm64+sve 256-bit'
		'sve512|qemu-aarch64 -cpu max,sve-default-vector-length=64|arm64+sve 512-bit')
	control_flags=-march=armv8.2-a+sve
	;;
*)
	echo "dispatch-test: no levels for $arch" >&2
	exit 2
	;;
esac
mkdir -p "$build"

# Control: the lowest level must stop a binary built above it, or a pass proves nothing.
IFS='|' read -r name emu _ <<<"${levels[0]}"
read -ra emu_cmd <<<"$emu"
printf '%s\n' 'int main(int c, char **v) { double a[256], s = 0;' \
	'for (int i = 0; i < 256; ++i) a[i] = i * c;' \
	'for (int i = 0; i < 256; ++i) s += a[i] * a[i]; return s < 0; }' |
	"${CC:-cc}" -O3 "$control_flags" -x c - -o "$build/emulator_control"
if "${emu_cmd[@]}" "$build/emulator_control" >/dev/null 2>&1; then
	echo "FAIL control: '$emu' ran a $control_flags binary" >&2
	exit 1
fi
echo "ok   control: '$emu' stops a $control_flags binary"

cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DFINUFFT_BUILD_TESTS=ON \
	-DFINUFFT_DISPATCH=ON "$@"
cmake --build "$build"

fail=0
for level in "${levels[@]}"; do
	IFS='|' read -r name emu tier <<<"$level"
	read -ra emu_cmd <<<"$emu"
	for t in finufft1d_test finufft1d_testf; do
		if ! out=$("${emu_cmd[@]}" "$build/test/$t" 1e2 2e2 1e-4 1 2>&1); then
			echo "FAIL $name: $t exited nonzero under '$emu'"
			tail -n 5 <<<"$out"
			fail=1
			continue
		fi
		got=$(sed -n 's/.*new plan: FINUFFT version [^ ]* (\(.*\)) .*/\1/p' <<<"$out" | sort -u | paste -sd,)
		if [ "$got" = "$tier" ]; then
			echo "ok   $name: $t plans ran tier $tier"
		else
			echo "FAIL $name: $t plans ran tier '$got', expected $tier"
			fail=1
		fi
	done
	cmake "$build" "-DCMAKE_TEST_LAUNCHER=${emu// /;}" >/dev/null
	if ctest --test-dir "$build" --output-on-failure; then
		echo "ok   $name: ctest passes under '$emu'"
	else
		echo "FAIL $name: ctest under '$emu'"
		fail=1
	fi
done
exit $fail
