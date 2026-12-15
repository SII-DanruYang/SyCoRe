#!/usr/bin/env bash
# Run eight fixed settings for one hardware arm. Place output on shared storage.
set -euo pipefail
phase=${1:?cpu1, cpu8 or cuda}
inputs=${2:?frozen input directory}
out=${3:?shared output directory}
python=${PYTHON:-python3}
driver=$(cd "$(dirname "$0")" && pwd)/matched_fp64.py
case "$phase" in
    cpu1) device=cpu; threads=1 ;;
    cpu8) device=cpu; threads=8 ;;
    cuda) device=cuda; threads=1 ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
exec 9>"$out/.phase.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OMP_NUM_THREADS=$threads
export VECLIB_MAXIMUM_THREADS=$threads BLIS_NUM_THREADS=$threads
started=$(date +%s)
printf '%s\n' "$(hostname)" > "$out/host.txt"
if [[ "$phase" == cuda ]]; then
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
    IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
    [[ ${#devices[@]} -eq 8 ]]
    nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$out/gpu-inventory.csv"
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
        --format=csv -l 2 >> "$out/gpu-metrics.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
fi
pids=()
for rank in {0..7}; do
    result="$out/rank-$rank.json"
    if [[ -f "$result" ]]; then
        continue
    fi
    (
        # Keep subprocesses in the launcher process group so an interruption releases the lease.
        if [[ "$phase" == cuda ]]; then
            export CUDA_VISIBLE_DEVICES=${devices[$rank]}
        fi
        timeout --foreground 840 "$python" "$driver" verify --device "$device" > "$out/rank-$rank.verify.json"
        timeout --foreground 840 "$python" "$driver" run --rank "$rank" --device "$device" \
            --inputs "$inputs" --out "$result"
    ) >> "$out/rank-$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
ended=$(date +%s)
printf '%s\n' "$((ended - started))" > "$out/phase-seconds.tmp"
mv "$out/phase-seconds.tmp" "$out/phase-seconds.txt"
(( failed == 0 ))
