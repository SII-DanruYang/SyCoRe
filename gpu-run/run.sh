#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=quick
data="$root/data"
out="$PWD/out"
while (($#)); do
  case "$1" in
    --quick|--full) mode=${1#--}; shift ;;
    --data-dir|--out)
      if (($# < 2)); then echo "Missing path for $1" >&2; exit 2; fi
      if [[ $1 == --data-dir ]]; then data=$2; else out=$2; fi
      shift 2 ;;
    --help) echo "Usage: bash run.sh [--quick|--full] [--data-dir DIR] [--out DIR]"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ $data == "$root/data" ]]; then bash "$root/restore.sh"; fi
mkdir -p "$out"
out=$(cd -- "$out" && pwd)
printf '{"status":"FAIL","error":"Run did not reach numerical comparison"}\n' > "$out/compare.json"
if [[ ! -d $data ]]; then
  echo "Data directory $data is missing. See README.md and data/MANIFEST.tsv." >&2
  exit 2
fi
data=$(cd -- "$data" && pwd)
cuda=0
set --
if [[ ${CUDA_VISIBLE_DEVICES:-auto} != -1 ]] &&
   [[ ${CUDA_VISIBLE_DEVICES-auto} != "" ]] &&
   command -v nvidia-smi >/dev/null &&
   nvidia-smi -L > "$out/gpu.txt" 2>&1 &&
   grep -q '^GPU ' "$out/gpu.txt"; then
  cuda=1
  visible=${CUDA_VISIBLE_DEVICES:-0}
  set -- --gpus "device=${visible%%,*}"
else
  echo "NVIDIA GPU unavailable. Running CPU fallback."
fi

export BIOGPU_CUDA="$cuda"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
if [[ -z ${GPU_RUN_PYTHON:-} && ${PIP_NO_INDEX:-0} != 1 && ${PIP_NO_INDEX:-0} != true ]] && command -v docker >/dev/null && docker info >/dev/null 2>&1; then
  image=$(docker build --quiet --build-arg "BIOGPU_CUDA=$cuda" "$root")
  exec docker run --rm "$@" --network none --user "$(id -u):$(id -g)" \
    -e "BIOGPU_CUDA=$cuda" -e CUDA_VISIBLE_DEVICES=0 -e "BIOGPU_FIT_WORKERS=${BIOGPU_FIT_WORKERS:-8}" \
    --mount "type=bind,source=$data,target=/inputs,readonly" \
    --mount "type=bind,source=$out,target=/outputs" \
    "$image" "$mode" /inputs /outputs
fi

# Native execution uses the same pinned wheel sets without nested Docker.
python=${GPU_RUN_PYTHON:-python3}
"$python" -c 'import sys; sys.exit(0 if (3, 9) <= sys.version_info[:2] <= (3, 12) else 1)' || {
  echo "BioGPU requires Python 3.9 through 3.12; select a supported runtime in GPU_RUN_PYTHON." >&2
  exit 2
}
if [[ -z ${GPU_RUN_PYTHON:-} ]]; then
  venv="$out/.venv-${cuda}"
  "$python" -m venv "$venv"
  python="$venv/bin/python"
  "$python" -m pip install --disable-pip-version-check --only-binary=:all: --no-deps -r "$root/requirements.txt"
  if ((cuda)); then
    "$python" -m pip install --disable-pip-version-check --only-binary=:all: --no-deps -r "$root/requirements-cuda.txt"
  fi
fi
if ((cuda)); then
  export CUDA_VISIBLE_DEVICES="${visible%%,*}"
fi
exec "$python" "$root/runner.py" "$mode" "$data" "$out"
