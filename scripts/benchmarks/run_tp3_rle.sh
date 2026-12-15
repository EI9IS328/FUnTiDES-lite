#!/usr/bin/env bash
# TP3 RLE campaign: cost and size of each compression setting on S, M, L.
# Usage (from the repository root, after building build/bin/semproxy):
#   bash scripts/benchmarks/run_tp3_rle.sh            # sizes 12..40, 3 repetitions
#   SIZES="12 16" REPS=1 bash scripts/benchmarks/run_tp3_rle.sh   # quick test
# Results: benchmarks/results/tp3-rle/<size>/<setting>/run<r>/metrics.json,
# then a summary table: python3 scripts/benchmarks/summarize_tp3_rle.py
set -euo pipefail

EXE="${EXE:-$PWD/build/bin/semproxy}"
SIZES="${SIZES:-12 16 20 24 28 32 35 38 40}"
REPS="${REPS:-3}"
OUT="${OUT:-$PWD/benchmarks/results/tp3-rle}"
COMMON="--timemax 1.5 --dt 0.001 --snap-time-interval 20 --outputs snapshots"

declare -A SETTINGS=(
  [none]=""
  [raw]="--is-snapshots"
  [raw_rle]="--rle"
  [q16]="--quantize-bits 16"
  [q16_rle]="--quantize-bits 16 --rle"
  [q16_adaptive]="--quantize-bits 16 --rle --rle-adaptive"
  [q8]="--quantize-bits 8"
  [q8_rle]="--quantize-bits 8 --rle"
  [q8_adaptive]="--quantize-bits 8 --rle --rle-adaptive"
)

[ -x "$EXE" ] || { echo "Missing executable: $EXE" >&2; exit 1; }
for size in $SIZES; do
  for rep in $(seq 1 "$REPS"); do
    for name in "${!SETTINGS[@]}"; do
      dir="$OUT/$size/$name/run$rep"
      rm -rf "$dir" && mkdir -p "$dir"
      echo "size=$size setting=$name rep=$rep"
      ( cd "$dir" && "$EXE" --ex "$size" --ey "$size" --ez "$size" $COMMON \
          ${SETTINGS[$name]} --snap-folder snaps > log.txt 2>&1 )
      # Keep metrics and CSVs, drop the bulky raw data to save disk space.
      rm -f "$dir"/snaps/*.bin "$dir"/snaps/*.qbin "$dir"/rle/*.rle
    done
  done
done
echo "Done. Summary: python3 scripts/benchmarks/summarize_tp3_rle.py $OUT"
