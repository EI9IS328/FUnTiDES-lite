#!/usr/bin/env bash
# Build each backend once, then run the existing TP2 measurement protocols.
set -Eeuo pipefail
trap 'printf "Erreur à la ligne %s : arrêt de la campagne.\n" "$LINENO" >&2' ERR

fail() {
    printf 'Erreur : %s\n' "$*" >&2
    exit 1
}

[[ $# -eq 0 ]] || fail "Ce script s'utilise sans argument : bash $0"

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd -P)
BUILD_DIR="$PROJECT_ROOT/build"
RESULTS_DIR="$PROJECT_ROOT/benchmarks/results"
NVCC_WRAPPER="$PROJECT_ROOT/external/kokkos/bin/nvcc_wrapper"
cd -- "$PROJECT_ROOT"

check_directory() {
    [[ ! -L "$1" ]] || fail "Chemin refusé : $1 est un lien symbolique."
    [[ ! -e "$1" || -d "$1" ]] || fail "Un répertoire est attendu : $1"
}

clean_build() {
    # Called once, before the first configuration; both backends reuse this path.
    check_directory "$BUILD_DIR"
    printf 'Nettoyage : %s\n' "$BUILD_DIR"
    rm -rf -- "$BUILD_DIR"
}

# Prefer the CREMI toolkit when installed, otherwise keep the caller's environment.
if [[ -x /usr/local/cuda-13.0/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-13.0
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Check dependencies and cleanup targets before changing any generated files.
for program in cmake make c++ python3; do
    command -v "$program" >/dev/null || fail "Commande manquante : $program"
done
[[ -f "$PROJECT_ROOT/CMakeLists.txt" ]] || fail "Racine du projet introuvable."
[[ -f "$PROJECT_ROOT/external/kokkos/CMakeLists.txt" ]] || fail "Le sous-module Kokkos doit être présent."
check_directory "$BUILD_DIR"
check_directory "$RESULTS_DIR"
CMAKE_HELP=$(cmake --help)
[[ "$CMAKE_HELP" == *"--fresh"* ]] || fail "CMake doit prendre en charge --fresh pour reconfigurer build/."

check_cuda() {
    local program gpu_names
    for program in nvcc nvidia-smi; do
        command -v "$program" >/dev/null || fail "Commande manquante : $program"
    done
    [[ -x "$NVCC_WRAPPER" ]] || fail "Le sous-module Kokkos doit fournir nvcc_wrapper."
    [[ ${CUDA_VISIBLE_DEVICES-unset} != "" && ${CUDA_VISIBLE_DEVICES-unset} != "-1" ]] || \
        fail "CUDA_VISIBLE_DEVICES masque les GPU."
    gpu_names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
    [[ -n "$gpu_names" ]] || fail "Aucun GPU NVIDIA détecté pour les campagnes CUDA."
    printf 'GPU détecté(s) :\n%s\n' "$gpu_names"
    # This application uses one GPU. Respect a device selected by the caller.
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
    [[ "$CUDA_VISIBLE_DEVICES" != *,* ]] || fail "Sélectionner un seul GPU dans CUDA_VISIBLE_DEVICES."
    printf 'GPU sélectionné : CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES"
}

# Fixed numerical-library settings; scaling scripts set their own simulation pools.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export KOKKOS_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_THREAD_LIMIT="$OMP_NUM_THREADS"
export OMP_DYNAMIC=FALSE
# Importing Matplotlib can pin the Python driver and all its children to one core.
# Scaling drivers set their own placement for each simulation.
CUDA_OMP_PROC_BIND="${OMP_PROC_BIND:-spread}"
export OMP_PROC_BIND=false
export OMP_PLACES="${OMP_PLACES:-cores}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

standalone=true
[[ ${BASH_SOURCE[0]} == "$0" ]] || standalone=false
python3 -B - "$PROJECT_ROOT" "$standalone" <<'PY'
from pathlib import Path
import os
import sys

try:
    root = Path(sys.argv[1])
    sys.path.insert(0, str(root / "scripts/benchmarks"))
    from common import check_storage, cpu_resources, load_config
    resources = cpu_resources()
    cpus = resources["affinity_cpus"]
    cores = resources["physical_cores"]
    print(f"CPU : {resources['cpu_model'] or 'inconnu'}", flush=True)
    print(f"CPU logiques accessibles : {len(cpus)} | Cœurs physiques : {cores or 'inconnus'}", flush=True)
    import numpy
    import matplotlib
    if hasattr(os, "sched_getaffinity") and sorted(os.sched_getaffinity(0)) != cpus:
        raise ValueError("Affinité CPU modifiée pendant les imports Python. "
                         "Les simulations risquent de partager les mêmes cœurs.")
    folder = root / "scripts/benchmarks"
    config = load_config(folder / "config.json", check_executable=False)
    if Path(config["executable"]) != root / "build/bin/semproxy":
        raise ValueError("config.json doit utiliser ../../build/bin/semproxy")
    load_config(folder / "compare_config.json", "compare", check_executable=False)
    if sys.argv[2] == "true":
        from estimate_tp2_storage import estimate_all
        peak = max(row["peak_bytes"] for row in estimate_all(folder))
        work = check_storage(config, peak)
        print(f"Pic brut nominal {peak/1e9:.3f} GB dans {work}, contrôle avant chaque essai.", flush=True)
    limit = cores or len(cpus)
    requested = int(os.environ["OMP_NUM_THREADS"])
    if requested <= 0:
        raise ValueError("OMP_NUM_THREADS doit être positif")
    strong = load_config(folder / "strong_scaling_config.json", "strong", check_executable=False)
    weak = load_config(folder / "weak_scaling_config.json", "weak", check_executable=False)
    weak_threads = [c["threads"] for c in weak["cases"]]
    print(f"Threads OpenMP demandés : strong {strong['threads']} | weak {weak_threads}", flush=True)
    requested = max(requested, max(strong["threads"]), max(weak_threads))
    if requested > limit:
        raise ValueError(f"{requested} threads demandés, capacité CPU détectée : {limit}")
except (ImportError, OSError, ValueError, KeyError, TypeError) as error:
    sys.exit(f"Prérequis non satisfaits : {error}")
print("Prérequis Python, configurations et ressources CPU : OK", flush=True)
PY

set_backend_affinity() {
    if [[ "$1" == cuda ]]; then
        export OMP_PROC_BIND="$CUDA_OMP_PROC_BIND"
    else
        export OMP_PROC_BIND=false
    fi
}

verify_backend() {
    local expected=OpenMP help_text
    if [[ "$1" == cuda ]]; then expected=Cuda; fi
    help_text=$("$BUILD_DIR/bin/semproxy" --kokkos-num-threads=1 --help) || return 1
    [[ $'\n'"$help_text"$'\n' == *$'\n'"Kokkos execution space: $expected"$'\n'* ]]
}

reuse_backend() {
    local backend="$1" cuda=OFF cache="$BUILD_DIR/CMakeCache.txt"
    if [[ "$backend" == cuda ]]; then cuda=ON; fi
    [[ -f "$cache" && -x "$BUILD_DIR/bin/semproxy" ]] || return 1
    grep -Fxq 'CMAKE_BUILD_TYPE:STRING=Release' "$cache" || return 1
    grep -Fxq "ENABLE_CUDA:BOOL=$cuda" "$cache" || return 1
    grep -Fxq 'USE_KOKKOS:BOOL=ON' "$cache" || return 1
    set_backend_affinity "$backend"
    printf 'Vérification du build %s existant\n' "$backend"
    cmake --build "$BUILD_DIR" --target semproxy render_slice_ppm --parallel 4 || return 1
    verify_backend "$backend" || return 1
}

build_backend() {
    local backend="$1" expected=OpenMP cuda=OFF
    local -a configure_args=(--fresh)
    set_backend_affinity "$backend"
    if [[ "$backend" == cuda ]]; then
        # Both CPU scaling campaigns are done. Restore the original CUDA host policy.
        export OMP_PROC_BIND="$CUDA_OMP_PROC_BIND"
        cuda=ON
        expected=Cuda
    else
        configure_args+=("-DCMAKE_CXX_COMPILER=$(command -v c++)")
    fi
    printf 'Compilation Release/Kokkos/%s\n' "$expected"
    cmake "${configure_args[@]}" -S "$PROJECT_ROOT" -B "$BUILD_DIR" -G "Unix Makefiles" \
        -DCMAKE_BUILD_TYPE=Release -DUSE_KOKKOS=ON -DUSE_VECTOR=OFF \
        -DENABLE_CUDA="$cuda" -DCOMPILE_SEM=ON
    cmake --build "$BUILD_DIR" --target semproxy render_slice_ppm --parallel 4
    verify_backend "$backend" || \
        fail "Le backend compilé ne correspond pas à $expected."
}

# run_all.sh sources the setup and build functions, then chooses its own sequence.
if [[ $standalone == false ]]; then
    return 0
fi

# Each foreground command checks its reports and releases its own workspace.
# With errexit an incomplete campaign stops the sequence before the next one.
check_cuda
clean_build
build_backend openmp
printf '[1/4] Strong scaling OpenMP\n'
python3 "$SCRIPT_DIR/strong_scaling.py" "$SCRIPT_DIR/strong_scaling_config.json"
printf '[2/4] Weak scaling OpenMP\n'
python3 "$SCRIPT_DIR/weak_scaling.py" "$SCRIPT_DIR/weak_scaling_config.json"

build_backend cuda
printf '[3/4] Ad-hoc et in-situ CUDA\n'
python3 "$SCRIPT_DIR/compare.py" "$SCRIPT_DIR/compare_config.json"
printf '[4/4] Extrema sur CPU et GPU\n'
python3 "$SCRIPT_DIR/compare.py" "$SCRIPT_DIR/config.json" --compare-cpu-gpu

printf 'Campagnes terminées dans %s ; chaque dossier contient figures/.\n' "$RESULTS_DIR"
