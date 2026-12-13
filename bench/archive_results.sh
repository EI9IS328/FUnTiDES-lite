#!/bin/bash
# Copie dans results/ ce qu'il faut garder d'une campagne de bench.sh :
# métriques (JSON par run, all.csv), configuration, environnement et figures.
# Les sorties de la simulation (snapshots, sismos, slices) ne sont jamais copiées.
#
# Usage : bench/archive_results.sh bench_results/<job> [nom]
#         nom par défaut : <date>_<job>
set -e

SRC=${1:?usage : bench/archive_results.sh bench_results/<job> [nom]}
[ -f "${SRC}/bench_config.json" ] || { echo "${SRC} n'est pas un dossier de bench.sh"; exit 1; }

ROOT=$(cd "$(dirname "$0")/.." && pwd)
NAME=${2:-$(date +%F)_$(basename "${SRC}")}
DST=${ROOT}/results/${NAME}
[ -e "${DST}" ] && { echo "${DST} existe déjà"; exit 1; }
mkdir -p "${DST}"

cp "${SRC}"/bench_config.json "${DST}/"
for f in all.csv bench_env.txt; do
    [ -f "${SRC}/${f}" ] && cp "${SRC}/${f}" "${DST}/"
done
mkdir -p "${DST}/runs"
cp "${SRC}"/*__*__r*.json "${DST}/runs/" 2>/dev/null || true
[ -d "${SRC}/report" ] && cp -r "${SRC}/report" "${DST}/"
git -C "${ROOT}" rev-parse --short HEAD > "${DST}/COMMIT_ARCHIVE"

echo "Archivé dans ${DST} ($(du -sh "${DST}" | cut -f1))"
echo "Ajouter une ligne au tableau de results/README.md, puis : git add results/${NAME}"
