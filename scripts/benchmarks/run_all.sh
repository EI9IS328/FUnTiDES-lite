#!/usr/bin/env bash
# Run a new suite, or resume the latest one with --resume.
set -Eeuo pipefail

resume=false
if [[ $# -eq 1 && $1 == --resume ]]; then
    resume=true
    shift
elif [[ $# -ne 0 ]]; then
    printf 'Usage: bash %s [--resume]\n' "$0" >&2
    exit 2
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd -P)
RESULTS_DIR="$PROJECT_ROOT/benchmarks/results"

FIGURES_DIR="$PROJECT_ROOT/benchmarks/figure"
CONFIG="$SCRIPT_DIR/config.json"
COMPARE_CONFIG="$SCRIPT_DIR/compare_config.json"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
for path in "$PROJECT_ROOT/benchmarks" "$FIGURES_DIR" "$RESULTS_DIR"; do
    if [[ -L "$path" || ( -e "$path" && ! -d "$path" ) ]]; then
        printf 'Répertoire attendu sans lien symbolique : %s\n' "$path" >&2
        exit 1
    fi
done

campaigns=(tp2_protocol tp1 tp2_comparison tp2_cpu_gpu tp2_scalability tp2_slices tp2_histogram
           tp3_compression tp3_quantization tp3_peak_pressure tp3_ppm_formats tp3_ppm_workflows
           tp2_strong_scaling tp2_weak_scaling)
drivers=(benchmark_protocol benchmark compare compare scalability_model compare_slices benchmark_histogram
         benchmark_compression benchmark_quantization benchmark_peak compare_ppm_formats compare_ppm_workflows
         strong_scaling weak_scaling)

mkdir -p -- "$RESULTS_DIR"
# Use a writable lock file so exclusive locking also works on NFS.
exec {suite_lock}>>"$RESULTS_DIR/.run_all.lock"
if ! flock -n "$suite_lock"; then
    printf 'Impossible de verrouiller %s. Vérifier si une autre campagne tourne.\n' "$RESULTS_DIR" >&2
    exit 1
fi

# Preserve figures from suites launched before the directory was unified.
legacy_figures="$PROJECT_ROOT/benchmark/figure"
if [[ -d "$legacy_figures" && ! -L "$PROJECT_ROOT/benchmark" && ! -L "$legacy_figures" && ! -e "$FIGURES_DIR" ]]; then
    mv -T -- "$legacy_figures" "$FIGURES_DIR"
    rmdir -- "$PROJECT_ROOT/benchmark" 2>/dev/null || true
fi
mkdir -p -- "$FIGURES_DIR"

# Find the highest suite number, including a retry interrupted during archiving.
latest=0
for campaign in "${campaigns[@]}"; do
    for root in "$RESULTS_DIR" "$FIGURES_DIR"; do
        base="$root/$campaign"
        for path in "$base" "$base"-* "$base".incomplete.*; do
            [[ -e "$path" || -L "$path" ]] || continue
            number=${path#"$base"}
            number=${number%%.incomplete.*}
            number=${number#-}
            number=${number:-1}
            if [[ "$number" =~ ^[1-9][0-9]{0,8}$ ]] && (( number > latest )); then
                latest=$number
            fi
        done
    done
done
index=$latest
if ! "$resume" || (( index == 0 )); then
    index=$((latest + 1))
fi
suffix=""
if (( index > 1 )); then
    suffix="-$index"
fi
printf 'Série %s\n' "$index"

campaign_complete() {
    local campaign="$1" output="$2" figures="$3"
    [[ -d "$output" && ! -L "$output" && -d "$figures" && ! -L "$figures" ]] || return 1
    python3 -B - "$SCRIPT_DIR" "$campaign" "$output" "$figures" <<'PY'
import csv
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

scripts, campaign, output, figures = sys.argv[1:]
sys.path.insert(0, scripts)
from estimate_storage import sample_count
from common import get_sizes, load_config
output, figures = Path(output), Path(figures)

expected = {
    "tp2_protocol": "",
    "tp2_strong_scaling": "strong_scaling_snapshots strong_scaling_sismograms",
    "tp2_weak_scaling": "weak_scaling_snapshots weak_scaling_sismograms",
    "tp1": "workflow_times io_share volumes volume_model throughput",
    "tp2_comparison": "costs_snapshots costs_sismograms total_snapshots total_sismograms speedup writes temporal_precision",
    "tp2_cpu_gpu": "cpu_gpu_compute cpu_gpu_total cpu_gpu_volume cpu_gpu_breakdown",
    "tp2_scalability": "computational_scaling output_frequency cfl_scaling",
    "tp2_slices": "slice_volume slice_write slice_extraction slice_total slice_postprocessing",
    "tp2_histogram": "histogram_evolution",
    "tp3_compression": "compression_pressure_ratio compression_net_saved_s compression_overhead_pct rle_evolution compression_sismograms",
    "tp3_quantization": "quantization_field_errors quantization_statistics quantization_histograms",
    "tp3_peak_pressure": "peak_overhead peak_accuracy peak_memory peak_map_S peak_map_M peak_map_L",
    "tp3_ppm_formats": "ppm_formats",
    "tp3_ppm_workflows": "ppm_workflow_times ppm_workflow_volumes",
}[campaign].split()

def rows(name):
    with (output / name).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))

try:
    config = json.loads((output / "config.json").read_text())
    environment = json.loads((output / "environment.json").read_text())
    folder = Path(scripts)
    experiment = {"tp2_comparison": "compare", "tp3_peak_pressure": "compare",
                  "tp2_strong_scaling": "strong", "tp2_weak_scaling": "weak"}.get(campaign)
    config_path = folder / (f"{experiment}_scaling_config.json" if experiment in ("strong", "weak")
                            else "compare_config.json" if experiment == "compare" else "config.json")
    current = load_config(config_path, experiment, check_executable=False)
    # Automatically selected physical cores are recorded in the scaling results.
    if experiment in ("strong", "weak") and not current.get("cpu_ids"):
        current["cpu_ids"] = config.get("cpu_ids", [])
    if any(config.get(key) != value for key, value in current.items()):
        sys.exit(1)
    if campaign in ("tp2_strong_scaling", "tp2_weak_scaling") and config.get("protocol") == "compute":
        expected = ["weak_scaling" if campaign == "tp2_weak_scaling" else "strong_scaling"]
    if campaign == "tp1":
        if environment.get("tp1_protocol") == "offline_statistics":
            expected = ["workflow_times", "io_share", "write_persistence", "volume_model"]
        params = config["parameters"]
        steps = range(0, sample_count(params), params["snap-time-interval"])
        for case in ("S", "M", "L"):
            trial = f"{case}-n{config['sizes'][case]}-run01"
            expected.append(f"sismos_{trial}")
            if len(steps) >= 3:
                expected.append(f"propagation_{trial}")
            else:
                expected.extend(f"snapshot_{step}_{trial}" for step in steps)
    if campaign == "tp2_comparison":
        if environment.get("tp2_comparison_protocol") == "persistent_outputs":
            expected[expected.index("speedup")] = "workflow_gain"
        expected.extend(f"peak_evolution_n{config['sizes'][case]}" for case in ("S", "M", "L"))
    reports = ["config.json", "environment.json", "summary.csv"]
    if campaign == "tp1" and environment.get("tp1_protocol") == "offline_statistics":
        reports.append("volume_extrapolation.csv")
    if campaign == "tp2_comparison" and environment.get("tp2_comparison_protocol") == "persistent_outputs":
        reports.append("workflow_pairs.csv")
    if campaign != "tp2_protocol":
        reports.append("per_field.csv" if campaign == "tp3_quantization" else "runs.csv")
    reports.extend({
        "tp2_protocol": ["protocol.json", "overhead_runs.csv", "overhead_pairs.csv",
                         "uvm_steps.csv", "uvm_pairs.csv", "vram.csv"],
        "tp2_comparison": ["validation.csv", "precision.csv", "sampling_validation.csv"],
        "tp2_cpu_gpu": ["extrema.csv"],
        "tp2_scalability": ["scaling_exponents.csv", "extrapolation.csv"],
        "tp2_slices": ["paired_gains.csv"],
        "tp2_histogram": ["validation.csv"],
        "tp3_compression": ["per_field.csv"],
        "tp3_peak_pressure": ["precision.csv"],
        "tp3_ppm_workflows": ["pairs.csv"],
    }.get(campaign, []))
    files = [output / name for name in reports] + [figures / f"{name}.svg" for name in expected]
    complete = all(not path.is_symlink() and path.is_file() and path.stat().st_size for path in files)
    if complete:
        repetitions = config["repetitions"]
        sizes = len(get_sizes(config))
        steps = sample_count(config["parameters"])
        cadence = config["parameters"]["snap-time-interval"]
        fields = len(range(0, steps, cadence))
        counts = {
            "tp1": sizes * repetitions,
            "tp2_comparison": 4 * sizes * repetitions,
            "tp2_cpu_gpu": 2 * sizes * repetitions,
            "tp2_scalability": len(config.get("scalability_trials", [])) * repetitions,
            "tp2_slices": 2 * sizes * repetitions,
            "tp2_histogram": 6 * repetitions,
            "tp3_compression": 33 * repetitions,
            "tp3_peak_pressure": 6 * repetitions,
            "tp3_ppm_formats": 3 * len(config.get("ppm_sizes", config["sizes"])) * repetitions,
            "tp3_ppm_workflows": 6 * repetitions,
        }
        if campaign == "tp2_protocol":
            protocol = json.loads((output / "protocol.json").read_text())
            repeats = protocol["repetitions"]
            complete = (
                protocol["studies"] == ["overhead", "uvm", "vram"]
                and protocol["fsync_outputs"] is True
                and len(rows("overhead_runs.csv")) == 2 * repeats
                and len(rows("overhead_pairs.csv")) == repeats
                and len(rows("uvm_pairs.csv")) == repeats
                and len(rows("uvm_steps.csv")) == repeats * len(range(cadence + 1, steps, cadence))
                and {row["case"] for row in rows("vram.csv")} == {"S", "M", "L"}
                and len(rows("summary.csv")) == 2
                and repeats >= 5
            )
        elif campaign == "tp3_quantization":
            fields_rows = rows("per_field.csv")
            measured = {(row["case"], int(row["bits"]), int(row["timestep_index"]))
                        for row in fields_rows}
            complete = measured == {(case, bits, step) for case in config["sizes"]
                                     for bits in (8, 16) for step in range(0, steps, cadence)}
            complete = complete and len(fields_rows) == 6 * fields
        elif campaign in ("tp2_strong_scaling", "tp2_weak_scaling"):
            from strong_scaling import saved_trials, trial_plan
            if campaign == "tp2_weak_scaling":
                from weak_scaling import scaling_cases
            else:
                from strong_scaling import scaling_cases
            plan = list(trial_plan(config, scaling_cases(config)))
            complete = len(saved_trials(output / "runs.csv", plan, config.get("protocol"))) == len(plan)
        else:
            complete = len(rows("runs.csv")) == counts[campaign]
        if campaign in ("tp2_comparison", "tp3_ppm_workflows", "tp2_slices"):
            pairs = {"tp2_comparison": ("workflow_pairs.csv", 2 * sizes),
                     "tp3_ppm_workflows": ("pairs.csv", 3),
                     "tp2_slices": ("paired_gains.csv", sizes)}
            name, number = pairs[campaign]
            complete = complete and len(rows(name)) == number * repetitions
        if complete:
            complete = all(ElementTree.parse(figures / f"{name}.svg").getroot().tag.endswith("}svg")
                           for name in expected)
        if campaign == "tp3_ppm_formats":
            complete = complete and config.get("ppm_sizes") == sorted(config["sizes"].values())
        if campaign == "tp2_protocol":
            complete = complete and repeats == config["repetitions"]
    if figures == output / "figures":
        # A previous process may have finished just before publishing its SVGs.
        # Drivers remove their work directory only after finishing their outputs.
        work = Path(environment["work_directory"])
        complete = complete and work.is_absolute() and work.parent.is_dir() and not work.exists()
except (OSError, ValueError, KeyError, TypeError, csv.Error, ElementTree.ParseError):
    complete = False
sys.exit(0 if complete else 1)
PY
}

publish_figures() {
    local output="$1" target="$2"
    mv -T -n -- "$output/figures" "$target"
    if [[ -e "$output/figures" ]]; then
        printf 'Destination déjà occupée : %s\n' "$target" >&2
        exit 1
    fi
    printf 'Figures disponibles dans %s\n' "$target"
}

active_backend=""
skipped=0
executed=0
tp1_rerun=false
tp1="$RESULTS_DIR/tp1$suffix"
suite_start=$SECONDS
for step in "${!campaigns[@]}"; do
    campaign=${campaigns[step]}
    name="$campaign$suffix"
    output="$RESULTS_DIR/$name"
    target="$FIGURES_DIR/$name"
    printf '\n[%d/%d] %s\n' "$((step + 1))" "${#campaigns[@]}" "$name"

    resume_trials=false
    if "$resume" && [[ "$campaign" == tp2_strong_scaling || "$campaign" == tp2_weak_scaling ]] &&
       [[ -f "$output/runs.csv" ]]; then
        # A complete CSV is sufficient even on a host without CUDA or the original build.
        if python3 -B - "$SCRIPT_DIR" "$campaign" "$output" "$target" <<'PY'
import json
from pathlib import Path
import sys

scripts, campaign, output, target = sys.argv[1:]
sys.path.insert(0, scripts)
from strong_scaling import restore_scaling
from common import load_config

weak = campaign == "tp2_weak_scaling"
experiment = "weak" if weak else "strong"
saved = json.loads((Path(output) / "config.json").read_text())
current = load_config(Path(scripts) / f"{experiment}_scaling_config.json", experiment, check_executable=False)
if not current.get("cpu_ids"):
    current["cpu_ids"] = saved.get("cpu_ids", [])
if saved != current:
    sys.exit(4)
sys.exit(0 if restore_scaling(Path(output), Path(target), weak) else 3)
PY
        then
            printf 'Mesures complètes, aucune simulation à relancer.\n'
            skipped=$((skipped + 1))
            continue
        else
            status=$?
            if (( status == 4 )); then
                printf 'Protocole de scaling modifié. Les anciennes mesures seront archivées.\n'
            elif (( status != 3 )); then
                printf 'Reprise refusée pour %s. Mesures conservées.\n' "$name" >&2
                exit "$status"
            else
                resume_trials=true
            fi
        fi
    elif "$resume"; then
        # The CFL figures depend on the TP1 timing reference in this suite.
        if [[ "$campaign" == tp2_scalability ]] &&
           { "$tp1_rerun" || [[ -f "$output/environment.json" &&
                               "$tp1/runs.csv" -nt "$output/environment.json" ]]; }; then
            printf 'La référence TP1 a changé. La campagne CFL sera relancée.\n'
        elif campaign_complete "$campaign" "$output" "$target"; then
            printf 'Déjà terminée.\n'
            skipped=$((skipped + 1))
            continue
        elif [[ ! -e "$target" && ! -L "$target" ]] &&
             campaign_complete "$campaign" "$output" "$output/figures"; then
            publish_figures "$output" "$target"
            skipped=$((skipped + 1))
            continue
        fi
    fi

    driver="$SCRIPT_DIR/${drivers[step]}.py"
    if [[ ! -f "$driver" ]]; then
        printf 'Script introuvable : %s\n' "$driver" >&2
        exit 1
    fi
    case "$campaign" in
        tp2_strong_scaling|tp2_weak_scaling) backend=openmp ;;
        *) backend=cuda ;;
    esac
    if [[ -z "$active_backend" ]]; then
        # The argument has been consumed and the TP2 script only runs setup when sourced.
        source "$SCRIPT_DIR/run_tp2.sh"
        if [[ "$backend" == cuda ]]; then
            check_cuda
        fi
        if ! "$resume"; then
            clean_build
        fi
    fi
    if [[ "$active_backend" != "$backend" ]]; then
        # During a resume, keep a matching build so its executable and
        # libraries can still satisfy the scaling driver's fingerprint.
        if ! "$resume" || [[ -n "$active_backend" ]] || ! reuse_backend "$backend"; then
            build_backend "$backend"
        fi
        active_backend=$backend
    fi

    if "$resume_trials"; then
        [[ ! -e "$target" && ! -L "$target" ]] || fail "Figures déjà publiées mais mesures incomplètes : $name"
    elif [[ -e "$output" || -L "$output" || -e "$target" || -L "$target" ]]; then
        [[ "$resume" == true ]] || fail "Destination déjà occupée : $name"
        archive=$(mktemp -d -- "$RESULTS_DIR/$name.incomplete.XXXXXXXX")
        if [[ -e "$output" || -L "$output" ]]; then
            mv -T -- "$output" "$archive/results"
        fi
        if [[ -e "$target" || -L "$target" ]]; then
            mv -T -- "$target" "$archive/figures"
        fi
        printf 'Résultats précédents conservés dans %s\n' "$archive"
    fi

    case "$campaign" in
        tp2_strong_scaling) args=("$SCRIPT_DIR/strong_scaling_config.json") ;;
        tp2_weak_scaling) args=("$SCRIPT_DIR/weak_scaling_config.json") ;;
        tp2_comparison|tp3_peak_pressure) args=("$COMPARE_CONFIG") ;;
        tp2_cpu_gpu) args=("$CONFIG" --compare-cpu-gpu) ;;
        tp2_protocol)
            repetitions=$(python3 -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["repetitions"])' "$CONFIG")
            args=("$CONFIG" --repetitions "$repetitions" --fsync-outputs)
            ;;
        tp2_scalability) args=("$tp1") ;;
        tp3_ppm_formats) args=() ;;
        *) args=("$CONFIG") ;;
    esac
    if "$resume_trials"; then
        args+=(--resume)
    fi
    campaign_start=$SECONDS
    FUNTIDES_CAMPAIGN="$name" python3 -u "$driver" "${args[@]}"
    campaign_complete "$campaign" "$output" "$output/figures" || fail "Résultats incomplets dans $output"
    publish_figures "$output" "$target"
    elapsed=$((SECONDS - campaign_start))
    printf 'Durée de %s : %dh %02dmin %02ds\n' "$name" \
        "$((elapsed / 3600))" "$((elapsed / 60 % 60))" "$((elapsed % 60))"
    if [[ "$campaign" == tp1 ]]; then
        tp1_rerun=true
    fi
    executed=$((executed + 1))
done

printf '\n%d campagnes exécutées, %d déjà terminées.\nMesures : %s\nFigures : %s\n' \
    "$executed" "$skipped" "$RESULTS_DIR" "$FIGURES_DIR"
elapsed=$((SECONDS - suite_start))
printf 'Durée de ce lancement : %dh %02dmin %02ds\n' \
    "$((elapsed / 3600))" "$((elapsed / 60 % 60))" "$((elapsed % 60))"
