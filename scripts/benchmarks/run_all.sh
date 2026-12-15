#!/usr/bin/env bash
# Run from anywhere with bash scripts/benchmarks/run_all.sh (no arguments).
set -Eeuo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/run_tp2.sh"

FIGURES_DIR="$PROJECT_ROOT/benchmark/figure"
CONFIG="$SCRIPT_DIR/config.json"
COMPARE_CONFIG="$SCRIPT_DIR/compare_config.json"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
check_directory "$PROJECT_ROOT/benchmark"
check_directory "$PROJECT_ROOT/benchmarks"
check_directory "$FIGURES_DIR"

# Reserve a common suffix for this suite if a previous run already exists.
campaigns=(tp2_strong_scaling tp2_weak_scaling tp1 tp2_comparison tp2_cpu_gpu
           tp2_scalability tp2_slices tp2_histogram tp3_compression tp3_quantization tp3_peak_pressure)
suffix=""
index=1
for script in strong_scaling weak_scaling benchmark compare scalability_model compare_slices \
              benchmark_histogram benchmark_compression benchmark_quantization benchmark_peak; do
    [[ -f "$SCRIPT_DIR/$script.py" ]] || fail "Script introuvable : $script.py"
done
while :; do
    available=true
    for campaign in "${campaigns[@]}"; do
        for root in "$RESULTS_DIR" "$FIGURES_DIR"; do
            path="$root/$campaign$suffix"
            if [[ -e "$path" || -L "$path" ]]; then
                available=false
                break 2
            fi
        done
    done
    if "$available"; then break; fi
    index=$((index + 1))
    suffix="-$index"
done
mkdir -p -- "$FIGURES_DIR" "$RESULTS_DIR"

step=0
run_campaign() {
    local name="${campaigns[step]}$suffix" script="$1"
    local output="$RESULTS_DIR/$name" target="$FIGURES_DIR/$name"
    shift
    step=$((step + 1))
    printf '\n[%d/%d] %s\n' "$step" "${#campaigns[@]}" "$name"
    FUNTIDES_CAMPAIGN="$name" python3 -u "$SCRIPT_DIR/$script.py" "$@"

    # Each benchmark validates its trials and frees its own temporary data.
    # Publish only complete figures, with no second copy in the results tree.
    [[ -s "$output/summary.csv" && -s "$output/config.json" && -s "$output/environment.json" ]] || \
        fail "Résultats incomplets dans $output"
    local figure
    for figure in "$output/figures/"*.svg; do
        [[ -f "$figure" && -s "$figure" && ! -L "$figure" ]] || fail "Figure absente ou vide : $figure"
    done
    mv -T -n -- "$output/figures" "$target"
    [[ ! -e "$output/figures" ]] || fail "Destination déjà occupée : $target"
    printf 'Figures disponibles dans %s\n' "$target"
}

clean_build
build_backend openmp
run_campaign strong_scaling "$SCRIPT_DIR/strong_scaling_config.json"
run_campaign weak_scaling "$SCRIPT_DIR/weak_scaling_config.json"

build_backend cuda
run_campaign benchmark "$CONFIG"
run_campaign compare "$COMPARE_CONFIG"
run_campaign compare "$CONFIG" --compare-cpu-gpu
run_campaign scalability_model "$RESULTS_DIR/tp1$suffix"
run_campaign compare_slices "$CONFIG"
run_campaign benchmark_histogram "$CONFIG"
run_campaign benchmark_compression "$CONFIG"
run_campaign benchmark_quantization "$CONFIG"
run_campaign benchmark_peak "$COMPARE_CONFIG"

printf '\n%d campagnes terminées.\nMesures : %s\nFigures : %s\n' "$step" "$RESULTS_DIR" "$FIGURES_DIR"
printf 'TP3.1 : comparaison des images P3/P6 non incluse (benchmark indisponible).\n'
