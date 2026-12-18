#!/usr/bin/env bash
# Profiles each kernel once with Nsight Compute and writes one CSV per kernel to results/ncu/.
# Also saves full .ncu-rep reports for two kernels, to open in the Nsight Compute GUI.
#
#   bash scripts/profile_ncu.sh
#
# Some cloud GPUs do not let users read performance counters (ERR_NVGPUCTRPERM).
# In that case this script writes results/ncu/STATUS.txt and exits without failing.
set -u
cd "$(dirname "$0")/.."
OUT=results/ncu
mkdir -p "$OUT"
NCU="${NCU:-$(command -v ncu || echo /usr/local/cuda/bin/ncu)}"
BENCH=./build/bench

if [ ! -x "$NCU" ]; then
  echo "ncu not found" | tee "$OUT/STATUS.txt"
  exit 0
fi
if [ ! -x "$BENCH" ]; then
  echo "build/bench missing: run make first" >&2
  exit 1
fi

METRICS=gpu__time_duration.sum,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,\
dram__bytes_read.sum,dram__bytes_write.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__registers_per_thread,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum

# label | kernel regex | launches to skip | bench arguments
# The first matching launch after the skip is the correctness run of the first benchmark shape.
JOBS=(
  "sgemm_naive|ctk::kernels|0|--op gemm --sizes 2048 --algo naive"
  "sgemm_smem_tiled|ctk::kernels|0|--op gemm --sizes 2048 --algo smem_tiled"
  "sgemm_reg_tiled_2d|ctk::kernels|0|--op gemm --sizes 2048 --algo reg_tiled_2d"
  "sgemm_vectorized|ctk::kernels|0|--op gemm --sizes 2048 --algo vectorized"
  "hgemm_wmma|ctk::kernels|0|--op hgemm --sizes 2048 --algo wmma"
  "softmax_block_reduce|ctk::kernels|0|--op softmax --algo block_reduce"
  "softmax_online|ctk::kernels|0|--op softmax --algo online"
  "layernorm_block_reduce|ctk::kernels|0|--op layernorm --algo block_reduce"
  "layernorm_warp_registers|ctk::kernels|0|--op layernorm --algo warp_registers"
  "attention_flash|flash_attn|2|--op attention --algo flash"
)

status=ok
for job in "${JOBS[@]}"; do
  IFS='|' read -r label regex skip args <<< "$job"
  echo "== $label"
  if ! "$NCU" --csv --page raw --kernel-name-base demangled -k "regex:$regex" \
       --launch-skip "$skip" --launch-count 1 --metrics "$METRICS" \
       $BENCH $args --iters 1 --warmup 0 > "$OUT/$label.raw" 2> "$OUT/$label.err"; then
    if grep -q "ERR_NVGPUCTRPERM" "$OUT/$label.raw" "$OUT/$label.err" 2>/dev/null; then
      status="no_permission"
      break
    fi
  fi
  # Keep only the CSV part (ncu prints the program's own output first).
  awk 'BEGIN{p=0} /^"ID"/{p=1} p' "$OUT/$label.raw" > "$OUT/$label.csv"
  [ -s "$OUT/$label.csv" ] || echo "   no CSV for $label (see $OUT/$label.err)"
done

if [ "$status" = "no_permission" ]; then
  echo "ncu could not read GPU performance counters on this machine (ERR_NVGPUCTRPERM)." | tee "$OUT/STATUS.txt"
  exit 0
fi

# Full reports for the two most interesting kernels.
"$NCU" --set full --kernel-name-base demangled -k regex:ctk::kernels --launch-count 1 -f \
  -o "$OUT/sgemm_vectorized_full" $BENCH --op gemm --sizes 2048 --algo vectorized --iters 1 --warmup 0 \
  > /dev/null 2>&1 || true
"$NCU" --set full --kernel-name-base demangled -k regex:flash_attn --launch-skip 2 --launch-count 1 -f \
  -o "$OUT/attention_flash_full" $BENCH --op attention --algo flash --iters 1 --warmup 0 \
  > /dev/null 2>&1 || true
rm -f "$OUT"/*.raw
echo "ok" > "$OUT/STATUS.txt"
echo "wrote $OUT"
