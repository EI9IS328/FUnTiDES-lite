#!/bin/bash
#SBATCH -C sirocco
#SBATCH --job-name=semproxy_bench
#SBATCH --output=logs/semproxy_bench_%j.log
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# Noeud exclusif : sinon d'autres jobs perturbent les mesures (temps, I/O).
# Si la file d'attente est trop longue, supprime cette ligne (et dis-le dans le rapport).
#SBATCH --exclusive

set -e

# Variables d'environnement (toutes facultatives) :
#   REPS=3  TIMEMAX=1.5  QUICK=0|1  SCENARIOS="all"  ONLY=<regex scénario:config>
#   BENCH_BIN=<binaire déjà compilé>  RES_DIR=<dossier>  PYTHON=python3  SIZES="S=40,M=70,L=100"
# Tout le pilotage (cas, ad-hoc, comparaisons) est dans bench/bench_stats.py.
REPS=${REPS:-3}
TIMEMAX=${TIMEMAX:-}
QUICK=${QUICK:-0}
SCENARIOS=${SCENARIOS:-all}
ONLY=${ONLY:-}
SIZES=${SIZES:-}
PYTHON=${PYTHON:-python3}

SRC_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
JOB=${SLURM_JOB_ID:-local}
RES_DIR=$(realpath -m "${RES_DIR:-${SRC_DIR}/bench_results/${JOB}}")
LOCAL_OUT=${TMPDIR:-/tmp}/bench_out_${JOB}
SHARED_OUT=${SRC_DIR}/bench_out_${JOB}

if [ -n "${BENCH_BIN:-}" ]; then
    BIN=${BENCH_BIN}
else
    module purge
    module load cmake/4.1.3
    module load gcc-toolchain/12.5.0
    module load git
    module load cuda-toolkit/12.9.1

    WORK_DIR=${TMPDIR:-/tmp}/semproxy_bench_${JOB}
    cd ${SRC_DIR}
    git submodule update --init --recursive

    rm -rf ${WORK_DIR} && mkdir -p ${WORK_DIR}
    tar -C ${SRC_DIR} --exclude=./build --exclude=./bench_results \
        --exclude=./snapshots --exclude=./sismos --exclude=./logs --exclude="./bench_out_*" \
        -cf - . | tar -C ${WORK_DIR} -xf -

    find ${WORK_DIR}/src -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.cc' -o -name '*.cpp' \) \
        -exec sed -i -E 's/([^:_a-zA-Z0-9])(fmin|fmax)\(/\1std::\2(/g' {} +

    mkdir -p ${WORK_DIR}/build && cd ${WORK_DIR}/build
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)
    GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' ' || true)
    if [ -z "${KOKKOS_ARCH:-}" ]; then
        case "${GPU_CC}" in
            6.0) KOKKOS_ARCH=PASCAL60 ;;
            6.1) KOKKOS_ARCH=PASCAL61 ;;
            7.0) KOKKOS_ARCH=VOLTA70 ;;
            7.5) KOKKOS_ARCH=TURING75 ;;
            8.0) KOKKOS_ARCH=AMPERE80 ;;
            8.6) KOKKOS_ARCH=AMPERE86 ;;
            8.9) KOKKOS_ARCH=ADA89 ;;
            9.0) KOKKOS_ARCH=HOPPER90 ;;
            *)   KOKKOS_ARCH=VOLTA70
                 echo "ATTENTION : GPU non détecté (compute_cap='${GPU_CC}'), VOLTA70 par défaut" ;;
        esac
    fi
    echo "Noeud : $(hostname)   GPU : ${GPU_NAME:-aucun}   -> -DKokkos_ARCH_${KOKKOS_ARCH}=ON"

    cmake .. -DUSE_KOKKOS=ON -DENABLE_CUDA=ON -DUSE_VECTOR=OFF -DKokkos_ARCH_${KOKKOS_ARCH}=ON
    make

    LIBCUDA_DIR=/usr/lib64
    mkdir -p ${WORK_DIR}/cudalib
    ln -sf ${LIBCUDA_DIR}/libcuda.so.1 ${WORK_DIR}/cudalib/libcuda.so.1
    export LD_LIBRARY_PATH=${WORK_DIR}/cudalib:${LD_LIBRARY_PATH:-}
    BIN=${WORK_DIR}/build/bin/semproxy
fi
BIN=$(realpath "${BIN}")

mkdir -p "${RES_DIR}"

{
    echo "date        : $(date -Is)"
    echo "hostname    : $(hostname)"
    echo "job         : ${JOB}"
    echo "reps        : ${REPS}   timemax : ${TIMEMAX:-défaut}   quick : ${QUICK}   scénarios : ${SCENARIOS}"
    echo "binaire     : ${BIN}"
    echo "commit      : $(git -C ${SRC_DIR} rev-parse --short HEAD 2>/dev/null || echo ?)"
    echo "cpu         : $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2)"
    echo "gpu         : $(nvidia-smi -L 2>/dev/null | head -1 || echo ?)"
    echo "python      : $(${PYTHON} --version 2>&1)"
    echo "--- stockage local  (${LOCAL_OUT})";   mkdir -p "${LOCAL_OUT}";   df -PT "${LOCAL_OUT}"  2>/dev/null | tail -1
    echo "--- stockage partagé (${SHARED_OUT})"; mkdir -p "${SHARED_OUT}";  df -PT "${SHARED_OUT}" 2>/dev/null | tail -1
} > "${RES_DIR}/bench_env.txt" 2>&1 || true

# Build sans GPU (BENCH_BIN) : --insitu-stats ne peut pas calculer sur le GPU.
WHERE=gpu
if [ -n "${BENCH_BIN:-}" ] && ! nvidia-smi -L >/dev/null 2>&1; then WHERE=host; fi

DRV=(${PYTHON} "${SRC_DIR}/bench/bench_stats.py" --bin "${BIN}" --out "${RES_DIR}" --reps "${REPS}"
     --scenarios ${SCENARIOS} --where "${WHERE}" --local-dir "${LOCAL_OUT}" --shared-dir "${SHARED_OUT}")
[ -n "${TIMEMAX}" ] && DRV+=(--timemax "${TIMEMAX}")
[ "${QUICK}" = "1" ] && DRV+=(--quick)
[ -n "${ONLY}" ]  && DRV+=(--only "${ONLY}")
[ -n "${SIZES}" ] && DRV+=(--sizes "${SIZES}")

"${DRV[@]}"
${PYTHON} "${SRC_DIR}/bench/bench_report.py" "${RES_DIR}" || echo "bench_report.py a échoué (les JSON sont conservés)"
${PYTHON} "${SRC_DIR}/bench/bench_scalability.py" "${RES_DIR}" || echo "bench_scalability.py a échoué (pas assez de runs 'mesh' ?)"
echo "Résultats : ${RES_DIR}"
