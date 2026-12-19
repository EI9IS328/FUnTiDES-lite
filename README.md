# FUnTiDES: Fast Unstructured Time Dynamic Equation Solver

**FUnTiDES** is a collection of simplified codes that represent real scientific applications. It serves as a standard tool for evaluating and comparing the performance of various high-performance computing (HPC) systems, particularly those used for scientific simulations.

---

## Included Applications

The current implementation includes two proxy applications for solving the 2nd-order acoustic wave equation in 2D and 3D:

- **SEM (Spectral Element Method)**
  A benchmark designed to simulate wave propagation using SEM, a Galerkin-based finite element method for solving partial differential equations (PDEs).

- **FD (Finite Difference Method)**
  A benchmark that uses finite-difference stencil operators to simulate wave propagation and solve PDEs.

A key feature of these proxy applications is their adaptability to different programming models and HPC architectures. They are also easy to build and run, making them accessible to both researchers and developers.

---

## Supported Programming Models

The SEM proxy currently supports:

- [Kokkos](https://kokkos.github.io/kokkos-core-wiki/) — for performance portability

> **Note**: Kokkos is included as a Git submodule and will be compiled automatically when enabled.

---

## Supported Data Containers

The current SEM proxy supports the following data container:

- `std::vector` (default for serial )

---

## Quick Start: Build and Run

### Step 1: Prepare the dependencies

```sh
git submodule update --init --recursive
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy matplotlib
```

All commands below are run from the repository root. The benchmark scripts
require CMake 3.24 or newer (`--fresh`), Make, Git, a C++ compiler and standard
Linux utilities (`taskset`, `flock`, `findmnt`). CUDA experiments require an
NVIDIA GPU, `nvcc` and `nvidia-smi`.

The reported experiments used Kokkos 4.7.2 (commit `6739bc623`), GCC 14.2
and Release builds on CREMI. Check the submodule version with:

```sh
git -C external/kokkos describe --tags
```

For reproducibility, the expected tag is `4.7.02`. If the checked-out
project references another version, select the recorded revision before
compiling:

```sh
git -C external/kokkos checkout 6739bc623081648af9e752b616d9671527922cbf
```

### Step 2: Build SEM

For Kokkos/OpenMP:

```sh
cmake --fresh -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DUSE_KOKKOS=ON -DUSE_VECTOR=OFF -DENABLE_CUDA=OFF -DCOMPILE_SEM=ON
cmake --build build --target semproxy render_slice_ppm --parallel 4
```

For Kokkos/CUDA, on a machine with CUDA installed:

```sh
# CREMI: select CUDA 13.0 when installed
if [ -x /usr/local/cuda-13.0/bin/nvcc ]; then
  export CUDA_HOME=/usr/local/cuda-13.0
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi
cmake --fresh -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DUSE_KOKKOS=ON -DUSE_VECTOR=OFF -DENABLE_CUDA=ON -DCOMPILE_SEM=ON
cmake --build build --target semproxy render_slice_ppm --parallel 4
```

The sequential Vector backend can be built with
`-DUSE_KOKKOS=OFF -DUSE_VECTOR=ON -DENABLE_CUDA=OFF` in the same CMake command.
The benchmark suite selects and compiles its own backends automatically.

### Step 3: Run examples

```sh
./build/bin/semproxy --help

# Ad hoc: save pressure fields and the four receiver signals.
./build/bin/semproxy --ex 20 --ey 20 --ez 20 --order 2 \
  --mode ad-hoc --outputs both --is-snapshots \
  --dt 0.001 --timemax 1.5 --snap-time-interval 20 \
  --snap-folder snapshots --recepteur receivers.txt
python3 scripts/analyze.py --snapshots snapshots --sismos sismos.bin --dt 0.001
python3 scripts/visualisation/visualize.py snapshots snapshots --out-dir figures
python3 scripts/visualisation/visualize.py sismos sismos.bin --output figures/sismos.pdf

# In situ: calculate the same statistics during the simulation.
./build/bin/semproxy --ex 20 --ey 20 --ez 20 --order 2 \
  --mode in-situ --outputs both --dt 0.001 --timemax 1.5 \
  --snap-time-interval 20 --recepteur receivers.txt
```

The ad hoc run produces `statistics_ad-hoc.json` after Python analysis.
The in situ run produces `statistics_in-situ.json` directly. Both write
`metrics.json`. Use separate run directories when keeping multiple results.

---

## CMake Options

The following options can be used to configure your build:

| Option                 | Description                                                                 |
|------------------------|-----------------------------------------------------------------------------|
| `COMPILE_FD`           | Enable compilation of the FD proxy (default: ON)                            |
| `COMPILE_SEM`          | Enable compilation of the SEM proxy (default: ON)                           |
| `ENABLE_CUDA`          | Enable CUDA backend (used by Kokkos)                                        |
| `ENABLE_PYWRAP`        | Enable Python bindings via pybind11 (experimental)                          |
| `USE_KOKKOS`           | Enable Kokkos support (OpenMP on CPU, CUDA with `ENABLE_CUDA`)           |
| `USE_VECTOR`           | Use `std::vector` for data arrays (enabled by default unless Kokkos is used)|

---

## Organisation des outils Python

Les outils sont regroupés dans `scripts/` :

```text
scripts/
├── snapshot_io.py          # lecteur commun de mesh.bin et des pressions
├── analyze.py              # statistiques ad-hoc
├── benchmarks/            # campagnes, estimations et configurations JSON
└── visualisation/         # coupes, propagation et figure RLE
```

Les commandes ci-dessous s'exécutent depuis la racine du projet. Les résultats
des campagnes restent dans `benchmarks/results/` ; les résultats existants
ne sont pas déplacés. `scripts/benchmarks/snapshot_stats.py` est l'ancien outil
CSV : il est conservé sans adaptation et ne lit pas le nouveau format binaire.
Les statistiques binaires utilisent `scripts/analyze.py`.

## Campagne de mesures TP1, TP2 et TP3

Depuis la racine du projet, activer l'environnement Python contenant NumPy et
Matplotlib. La compilation utilise CMake avec `--fresh`, Make, un compilateur
C++ et le sous-module Kokkos. Pour les campagnes CUDA, prévoir un GPU NVIDIA,
`nvidia-smi` et le toolkit CUDA. Au CREMI, le lanceur sélectionne le toolkit
`/usr/local/cuda-13.0` s'il est installé. Les options de compilation Release
sont définies par `build_backend()` dans `scripts/benchmarks/run_tp2.sh`.

Les paramètres partagés sont dans `scripts/benchmarks/config.json`. Les tailles
de référence sont S = 20, M = 60 et L = 120 éléments par direction. Vérifier la
VRAM, le système de fichiers de travail et les tailles sur la machine du
rapport, avec un build CUDA Release à jour. Le pilote VRAM enregistre le pic
observé pour le processus à chaque taille. Un essai trop court ou une mesure
indisponible peut donner une case vide.

La configuration du rapport utilise un ordre spectral 2, un domaine de
2000 × 2000 × 2000 m, `dt = 0.001` s, `timemax = 1.5` s, une sortie tous les
20 pas et cinq répétitions. Les récepteurs sont définis dans `receivers.txt`.
Le stockage de travail est `/net/travail` avec un budget de 70 Go. Sur une
autre machine, adapter `storage.directory` et `storage.budget_gb`.

```sh
python3 scripts/benchmarks/benchmark_protocol.py scripts/benchmarks/config.json --study vram
```

Démarrer une série depuis la racine :

```sh
bash scripts/benchmarks/run_all.sh
```

Le lanceur nettoie `build/` au début d'une nouvelle série et compile d'abord
CUDA. Il utilise le même dossier avec `cmake --fresh` en passant à OpenMP.
Voici l'ordre avec les configurations fournies :

| Ordre | Dossier de campagne | Backend | Simulations |
|---:|---|---|---:|
| 1 | `tp2_protocol` | CUDA | 23 |
| 2 | `tp1` | CUDA | 35 |
| 3 | `tp2_comparison` | CUDA | 143 |
| 4 | `tp2_cpu_gpu` | CUDA | 70 |
| 5 | `tp2_scalability` | CUDA | 70 |
| 6 | `tp2_slices` | CUDA | 70 |
| 7 | `tp2_histogram` | CUDA | 33 |
| 8 | `tp3_compression` | CUDA | 165 |
| 9 | `tp3_quantization` | CUDA | 6 |
| 10 | `tp3_peak_pressure` | CUDA | 33 |
| 11 | `tp3_ppm_formats` | CUDA | 45 |
| 12 | `tp3_ppm_workflows` | CUDA | 30 |
| 13 | `tp2_strong_scaling` | OpenMP | 120 |
| 14 | `tp2_weak_scaling` | OpenMP | 120 |
| | Total | | **963** |

Les références et essais de précision sont compris. Les essais OpenMP
mesurent 200 pas chacun. Pour la comparaison des extrema, chaque traitement
est mesuré dans une simulation CUDA distincte. La durée réelle dépend de la machine.
Le lanceur affiche la durée de chaque campagne exécutée et celle du lancement.
Le protocole de mesure est exécuté en premier. Il contient cinq paires avec et
sans chronomètres, cinq paires de comparaison des pas suivant une sortie pour
l'étude UVM et un essai VRAM par taille de référence. Les résultats sont dans
les CSV de `tp2_protocol`, dont `summary.csv`, `uvm_steps.csv` et `vram.csv`.
Les mesures de VRAM sont des pics observés par échantillonnage et peuvent être
indisponibles pour une simulation courte. Cette campagne ne produit pas de figure.

Après interruption, relancer la dernière série depuis la même machine et avec
les mêmes paramètres :

```sh
bash scripts/benchmarks/run_all.sh --resume
```

Le lanceur vérifie les fichiers de résultats, le nombre d'essais et les PDF
attendus avant de sauter une campagne terminée. Il peut vérifier et réutiliser le
build du premier backend restant. Le strong et le weak scaling reprennent aux
paires d'essais manquantes si la configuration, la machine et le binaire sont
compatibles. Leurs figures manquantes peuvent être régénérées depuis un CSV
complet. Pour les autres campagnes interrompues, le lanceur archive les
mesures partielles et rejoue la campagne concernée. Le modèle CFL utilise la
référence TP1 de la même série. Si cette référence est relancée pendant la
reprise, la campagne CFL est aussi relancée.

Les mesures et métadonnées sont dans `benchmarks/results/<campagne>/`. Les
figures publiées sont dans `benchmarks/figure/<campagne>/`. Lors du premier
lancement utilisant ce chemin, les anciennes figures de `benchmark/figure/`
sont déplacées si le nouveau dossier est absent. Les nouvelles
séries reçoivent un suffixe numérique lorsqu'il existe déjà des résultats.
Conserver les CSV, JSON, configurations et figures de la série utilisée dans
le rapport. Les données binaires temporaires sont retirées après validation
par les pilotes. Le volume mesuré correspond aux données écrites pendant
l'essai. Une interruption peut laisser des fichiers dans le dossier de
travail indiqué dans `environment.json`.

`storage.directory` fixe le répertoire de travail et `storage.budget_gb` le
budget des pilotes. Le TP1 dispose d'une estimation sans GPU :

```sh
python3 scripts/benchmarks/estimate_storage.py scripts/benchmarks/config.json
```

Les figures du TP1 distinguent le calcul du solveur (pression et interpolation
aux récepteurs), l'initialisation, le calcul des statistiques et l'écriture du
JSON des résultats. Le temps global couvre la simulation et l'analyse ad-hoc.
Le calcul des statistiques cumule les analyses des snapshots et des
sismogrammes pour chaque essai avant le calcul de la médiane des répétitions.
`workflow_times.pdf` détaille aussi les coûts d'écriture, de lecture et d'analyse
pour chaque type de sortie. `io_share.pdf` représente la part des E/S binaires
dans le temps du workflow. `write_persistence.pdf` compare le temps d'écriture
au temps d'écriture suivi de `fsync`, qui demande la persistance du fichier
sur le stockage. `volume_model.pdf` représente les volumes binaires mesurés
et vérifiés, maillage compris pour les snapshots. Les volumes théoriques
restent disponibles dans les CSV, avec l'extrapolation à 19 milliards de nœuds.

Le script `run_tp2.sh` reste disponible pour enchaîner ses quatre études
historiques. Lancé directement, il exécute les deux scalings OpenMP, puis les
comparaisons ad-hoc / in-situ et des extrema avec CUDA.

Pour lancer uniquement la référence TP1, avec un build CUDA Release :

```sh
python3 scripts/benchmarks/benchmark.py scripts/benchmarks/config.json
```

Lorsqu'un pilote est exécuté seul, il crée son propre dossier de campagne
dans `benchmarks/results/`, avec les figures dans son sous-dossier `figures/`.
Le lanceur `run_all.sh` utilise les noms du tableau et publie les figures
dans `benchmarks/figure/`.

### Reproduire les tableaux du rapport

Le script `scripts/benchmarks/report_tables.py` génère les tableaux Markdown
à partir des CSV et JSON des 14 campagnes dans `benchmarks/results/`.
Il utilise les fichiers de mesures enregistrés et les fonctions existantes
du modèle de scalabilité. Les gains sont recalculés par paire d'essais avant
agrégation. Les intervalles `[min, max]` décrivent la dispersion des répétitions
pour les temps et celle des snapshots pour la qualité de reconstruction.
Chaque tableau indique les fichiers sources. Aucune simulation ni compilation
n'est nécessaire.

Depuis la racine du projet, afficher ou sauvegarder les tableaux.

```sh
python3 scripts/benchmarks/report_tables.py
python3 scripts/benchmarks/report_tables.py > tableaux.md
```

Un autre répertoire contenant les résultats des 14 campagnes peut être fourni
comme argument.

```sh
python3 scripts/benchmarks/report_tables.py benchmarks/results
```

### Compiler le rapport

Le rapport utilise les figures PDF versionnées dans `benchmarks/figure/`.
Avec les sources LaTeX dans `report/main.tex`, utiliser `latexmk` et une
distribution LaTeX comprenant Babel français (`french.ldf`) ainsi que les
packages indiqués dans le préambule du rapport.

Depuis la racine du dépôt, sur la branche contenant les figures PDF et les sources :

```sh
latexmk -pdf -outdir=report report/main.tex
cp report/main.pdf rapport.pdf
```

Le PDF à remettre est `rapport.pdf`, à la racine du dépôt.

## Format binaire des snapshots : maillage partagé

Le maillage est fixe pendant une simulation. Les sorties utilisent deux fichiers
natifs sans en-tête ni remplissage, avec le même ordre de nœuds :

```text
snapshots/mesh.bin             : x0, y0, z0, x1, y1, z1, ... (float32)
snapshots/snapshot_<pas>.bin   : p0, p1, ...                 (float32)
```

`mesh.bin` est écrit une seule fois, au premier snapshot de chaque exécution.
Les coordonnées physiques et les pressions gardent leur précision ; les
identifiants ne sont plus écrits. La pression d'indice `i` correspond au
triplet de coordonnées d'indice `i`. Pour `n` nœuds et `T` snapshots, le volume
brut est `12*n + 4*n*T` octets. Le temps d'écriture du maillage est inclus dans
le premier snapshot et son volume est compté une fois dans `snapshot_mb`.

`scripts/snapshot_io.py` fournit le lecteur commun à `scripts/analyze.py` et
`scripts/visualisation/visualize.py`.
Le nombre de nœuds est déduit de la taille de `mesh.bin`. Les lecteurs vérifient
que chaque snapshot contient exactement une pression par nœud. La visualisation
charge le maillage une seule fois pour toute la série.

L'ancien format entrelacé `identifiant,x,y,z,pression` n'est plus pris en charge.
Les anciennes sorties restent sur disque mais doivent être régénérées dans un
nouveau dossier pour utiliser ces lecteurs. Les mesures archivées de l'ancien
format ne décrivent pas les coûts du nouveau : refaire la référence avant
d'évaluer un gain supplémentaire de compression. Les sismogrammes et le RLE
gardent leurs formats actuels.

Après recompilation, les commandes Python restent les mêmes :

```sh
python3 scripts/analyze.py --snapshots snapshots --dt 0.001
python3 scripts/visualisation/visualize.py snapshots snapshots --out-dir figures
```

`--dt` doit correspondre au pas réellement utilisé par la simulation. L'indice
du pas est conservé dans le nom du fichier.

Les sismogrammes `sismos.bin` contiennent deux entiers int32 (nombre de
récepteurs et nombre d'échantillons), puis une ligne float32 par pas de temps,
avec l'instant suivi d'une pression par récepteur. Les positions des
récepteurs sont lues dans `receivers.txt` (un triplet x, y, z par ligne).

## Figure de propagation à trois instants

Après une simulation produisant le nouveau format `mesh.bin` et les pressions
seules, choisir trois indices de snapshots présents dans le dossier :

```sh
python3 scripts/visualisation/visualize_propagation.py snapshots \
  --steps 200 400 600 --dt 0.001 --output figures/propagation.svg
```

`--dt` doit être celui réellement utilisé par la simulation. Les titres
indiquent `t = (indice + 1) * dt`, puisque l'indice 0 est sauvegardé après le
premier pas. Le script choisit le plan disponible le plus proche du milieu
du domaine ; `--z 1000` permet de demander un autre plan. Le plan réellement
retenu apparaît dans la figure et dans le terminal.

Les trois panneaux partagent une barre de couleurs, symétrique autour de zéro,
fixée par la pression absolue maximale des trois coupes choisies. Les pressions
ne sont pas normalisées séparément. Aucune interpolation des pressions n'est
effectuée. `--output` accepte SVG, PNG ou PDF. Ce script ne modifie ni les
statistiques ni `metrics.json`. Les histogrammes utilisent l'outil distinct
décrit ci-dessous.

## Histogrammes de pression à plusieurs instants

Le script ad-hoc utilise toutes les pressions des champs 3D sélectionnés, avec
un poids identique par nœud. Il ne se limite pas à une coupe. Depuis la racine :

```sh
python3 scripts/visualisation/pressure_histogram.py snapshots \
  --steps 600 900 1200 --dt 0.0005 --bins rice \
  --output figures/pressure_histogram.png
```

Les indices doivent exister, être distincts et croissants ; `--dt` doit être
celui de la simulation. Chaque instant possède sa propre distribution. Les
classes uniformes en pression sont communes aux distributions : leurs bornes
couvrent le minimum et le maximum de tous les champs sélectionnés.

`--bins rice` (défaut) choisit `ceil(2*n^(1/3))` classes, où `n` est le nombre
total de valeurs des champs sélectionnés. Pour trois champs de 64 481 201
nœuds, cela donne 1 157 classes. La règle dépend uniquement de l'effectif ;
elle ne garantit pas un découpage optimal pour un champ spatialement corrélé.
`--bins 500` fixe directement 500 classes. Si tous les champs sont constants,
Rice utilise une classe ; NumPy étend alors la plage de ±0,5 autour de la
valeur constante pour éviter une largeur nulle.

Le script lit le maillage une fois et chaque snapshot deux fois : pour établir
la plage commune, puis pour compter. Il ne conserve qu'un champ de pression à
la fois. La densité est `effectif / (nombre_de_nœuds * largeur_de_classe)`.
Le comptage doit retrouver tous les nœuds et l'intégrale numérique est affichée
dans le terminal, attendue à 1 aux arrondis flottants près.

La figure superpose les histogrammes en escalier. L'axe des pressions est
symlog, linéaire près de zéro avec un seuil égal à la plus petite largeur de
classe. L'axe des densités est logarithmique. Les classes vides restent à zéro
dans les données et ne sont pas tracées ; aucun pseudo-effectif n'est ajouté.
La densité est calculée dans les unités de pression d'origine : avec ces axes
transformés, une probabilité ne correspond pas directement à une aire à l'écran.

`--output` accepte PNG, SVG ou PDF. Le JSON de même nom conserve la méthode,
les bornes, effectifs, densités, intégrales, instants et paramètres d'affichage.
Le script ne modifie ni la simulation ni `metrics.json`. Pour vérifier le calcul :

```sh
python3 -B -m unittest discover -s tests -p test_pressure_histogram.py -v
```

### Histogrammes in situ

L'option `--histogram-edges` accepte un fichier texte contenant les bornes
strictement croissantes des classes, une par ligne. Elle s'utilise avec
`--mode in-situ` et `--outputs snapshots` ou `both`. Les effectifs sont calculés
sur CPU à chaque instant d'analyse, avec deux compteurs pour les valeurs hors
bornes. Ils sont écrits avec les autres statistiques dans le JSON.

La campagne construit les classes de Rice à partir d'une référence ad hoc par
taille, puis compare cinq paires de simulations avec et sans histogramme. Elle
mesure le surcoût, le volume JSON et la distance en variation totale entre
les distributions ad hoc et in situ.

```sh
python3 scripts/benchmarks/benchmark_histogram.py scripts/benchmarks/config.json
```

Les mesures du rapport se trouvent dans `benchmarks/results/tp2_histogram/`.

## TP2: separate snapshot and sismogram comparisons

Rebuild `semproxy` after these C++ changes. The new simulation option is
`--outputs snapshots|sismograms|both` (default: `both`). It selects raw outputs
in ad-hoc mode and the corresponding statistics in in-situ mode. Snapshot-only
runs skip receiver allocation and interpolation; signal-only runs skip field
statistics and snapshots. The pressure solver is unchanged.

From the repository root, using your Python environment with NumPy/Matplotlib:

```sh
python3 scripts/benchmarks/compare.py scripts/benchmarks/compare_config.json --cases S
python3 scripts/benchmarks/compare.py scripts/benchmarks/compare_config.json --cases S --data snapshots
python3 scripts/benchmarks/compare.py scripts/benchmarks/compare_config.json --cases S M L --data sismograms
```

Without `--cases`, all seven configured sizes are used; `--data` defaults to both independent campaigns.
Edit sizes, repetitions, physics and `precision_intervals` in the configuration.
Paths are relative to that JSON. Use the same executable and resource settings
throughout; for OpenMP, set `OMP_NUM_THREADS` before launching Python. This is
a problem-size study, not strong/weak scaling.

For each type and size, the script alternates ad-hoc/in-situ order across
repetitions. Both simulate every physical step. For timing, field statistics
use the same steps as the saved snapshots (0, k, 2k, ...); receiver statistics
use every step in both modes. The full workflow clock includes process startup,
simulation, raw writes, Python reads/analysis for ad-hoc, and statistics JSON
writing. JSON reading for reporting and report/figure generation are outside
this clock. No normalization per snapshot is applied.

Writing results is distinct from calculating statistics. In-situ field statistics
are streamed into JSON at selected steps; receiver statistics are written at the
end. No raw pressure histories are kept in situ. Reads of pressure in memory
belong to statistical calculation; raw disk reads occur only in ad-hoc.

Snapshots also get one in-situ reference at every step for S, M and L.
The precision study selects indices 0, k, 2k, ... from that reference for
each configured interval. Real ad-hoc trials validate the sampled values at the
timing cadence. These reference runs are excluded from timing medians.
With `--cases S` and both data types, the default configuration runs
21 simulations (20 timed runs and one precision reference).

The `benchmarks/results/ad-hoc-vs-in-situ-<backend>/` campaign contains
independent runs, logs, configuration/environment copies and progressive CSV
files. `<backend>` is the actual backend, such as `cuda`, `openmp` or `vector`:

- `runs.csv`: every timed run; `summary.csv`: medians by type, size and mode.
- `validation.csv`: paired statistics and absolute differences, without an
  arbitrary acceptance threshold. Invalid files/metadata still cause an error.
- `workflow_pairs.csv`: time gain computed for each ad-hoc/in-situ pair.
- `precision.csv`: peak loss and temporal mean error for each k, relative to
  the in-situ reference at every step.
- `sampling_validation.csv`: comparison of actual ad-hoc statistics with the
  full and subsampled in-situ reference at the timing cadence.

After all measurements, the script puts PDFs in the campaign's `figures/`
subdirectory. CSVs remain at the campaign root:

- `costs_snapshots.pdf`, `costs_sismograms.pdf`: log time axis, separate raw
  write with fsync, raw read, statistics calculation and statistics JSON write
  with fsync curves. Zero raw in-situ I/O is omitted from the log axis.
- `total_snapshots.pdf`, `total_sismograms.pdf`: actual complete workflow times
  from the independent campaigns, including physics and all result writes.
- `workflow_gain.pdf`: median and min–max of paired time gains,
  `100 * (T_ad-hoc - T_in-situ) / T_ad-hoc`.
- `writes.pdf`: grouped bars, rows for snapshots/signals, columns for total
  persistence time and volume (raw + statistics).
- `peak_evolution_n*.pdf`: in-situ maximum absolute pressure at every step versus
  actual ad-hoc sample points.
- `temporal_precision.pdf`: impact of snapshot cadence on peak loss and
  absolute error of the temporal mean of spatially averaged pressure.

Performance figures display medians and min–max dispersion. Raw individual results remain in CSV.
Different Python/NumPy and C++/Kokkos implementations affect analysis costs;
implicit GPU/host transfers are included in the phases accessing the data.
Outputs are synchronized with fsync; reads occur immediately afterwards
without dropping the system cache. Logs, metric files and reporting artifacts
are excluded from data volume totals.

## Comparaison des extrema CPU hôte / GPU

Les mesures du rapport ont été effectuées sur `kynes` (CREMI), avec le backend
CUDA et un GPU NVIDIA RTX 4000 Ada Generation. La campagne de référence est
archivée dans `benchmarks/results/tp2_cpu_gpu/`.

```sh
python3 scripts/benchmarks/compare.py scripts/benchmarks/config.json --compare-cpu-gpu --cases S M L
```

Le pilote utilise la configuration partagée et lance deux chemins in-situ
sur le même exécutable CUDA :
`--extrema-backend cpu` (parcours séquentiel après mise à disposition sur l'hôte)
et `--extrema-backend kokkos` (réduction GPU et retour des résultats).
Seuls les extrema changent de lieu de calcul, pas l'onde ni moyenne/variance.
Sans l'option C++ expérimentale, le traitement habituel reste automatique.
Kokkos/OpenMP permet de vérifier les chemins localement après compilation,
mais le pilote `--compare-cpu-gpu` exige CUDA et refuse de le présenter comme GPU.

Pour trois tailles et cinq répétitions, 30 simulations sont lancées, sans
snapshots bruts. Le dossier `benchmarks/results/extrema-cpu-vs-gpu/` contient
`runs.csv`, `summary.csv`, `extrema.csv`,
la configuration, l'environnement et les fichiers de chaque essai.
Les quatre figures de comparaison sont dans `figures/`.
La génération du rapport et des figures est hors des chronomètres.

## Strong scaling Kokkos/OpenMP

Cette expérience compare les workflows ad-hoc et in-situ sur un maillage fixe
de `40 × 40 × 40` éléments.
Elle utilise un build Release avec Kokkos/OpenMP et fait varier le nombre
de threads de 1 à 6. Les paramètres `timemax = 0.2` et `dt = 0.001` donnent
200 pas par essai. Chaque combinaison de threads, de mode et de type de sortie
est testée cinq fois. Cela représente 120 simulations. Le parcours des nombres
de threads et l'ordre des deux modes sont inversés une répétition sur deux.

Depuis la racine du projet, avec NumPy et Matplotlib disponibles :

```sh
python3 scripts/benchmarks/strong_scaling.py scripts/benchmarks/strong_scaling_config.json
```

Les snapshots et les sismogrammes sont étudiés séparément. Les deux modes
analysent les mêmes instants (tous les 20 pas pour les snapshots et chaque pas
pour les récepteurs, avec la configuration fournie). Les écritures sont suivies
de `fsync`. Le post-traitement Python ad-hoc utilise un seul cœur, le premier
de la liste sélectionnée. Le temps du workflow couvre la simulation et les
traitements nécessaires pour produire les statistiques. Les temps détaillés
et les volumes sont enregistrés dans `runs.csv`.

Le paramètre `protocol` vaut `workflow`. Le protocole `compute` reste disponible
pour mesurer uniquement le solveur.

Le champ `cpu_ids` contient les identifiants des processeurs logiques à
utiliser, dans l'ordre souhaité, avec un seul identifiant par cœur physique.
Pour un processeur hybride, sélectionner des cœurs du même type dans
l'affinité disponible. Pour chaque valeur de `p`, le pilote utilise les `p`
premiers identifiants et fixe l'affinité du processus avec `taskset`.
Avec `protocol: workflow`, une liste vide sélectionne automatiquement un CPU
logique par cœur physique, en privilégiant les cœurs de performance si les
groupes matériels d'un processeur Intel hybride sont disponibles. Le pilote
utilise les premiers `p` CPU sélectionnés et vérifie leur placement.
Les réglages OpenMP figurent dans
`environment.json` et les affinités affichées par OpenMP dans les
`openmp_affinity.json` de chaque essai. À un thread avec `cpu_ids` renseigné,
le pilote peut relever le CPU de la commande `taskset` si OpenMP ne l'affiche pas.

`benchmarks/results/strong-scaling/` contient `runs.csv`, `summary.csv`
et les figures `figures/strong_scaling_snapshots.pdf` et
`figures/strong_scaling_sismograms.pdf`. Chacune montre le temps de calcul du
solveur, le temps du workflow complet et son accélération `S(p) = T₁/Tₚ`.
`T₁` et `Tₚ` sont les médianes des temps pour un et `p` threads, pour chaque
mode et chaque type de sortie. La droite idéale vaut `p`. L'efficacité forte
`100 × S(p)/p` est aussi enregistrée dans `summary.csv`. Les bandes min–max
des accélérations utilisent la même référence médiane à un thread.
Les cinq essais sont conservés dans le CSV et les 200 pas comprennent les
premiers pas de chaque exécution.

## Weak scaling Kokkos/OpenMP

Le weak scaling augmente le maillage et le domaine physique avec le nombre
de threads. La taille d'un élément reste fixe dans chaque direction. Le
nombre d'éléments par thread reste constant. Le premier cas utilise un
thread et sert de référence.

```sh
python3 scripts/benchmarks/weak_scaling.py scripts/benchmarks/weak_scaling_config.json
```

| Threads | Maillage | Éléments par thread |
|---:|---|---:|
| 1 | 20 × 20 × 20 | 8 000 |
| 2 | 40 × 20 × 20 | 8 000 |
| 3 | 40 × 30 × 20 | 8 000 |
| 4 | 40 × 40 × 20 | 8 000 |
| 5 | 40 × 40 × 25 | 8 000 |
| 6 | 40 × 40 × 30 | 8 000 |

Les règles du strong scaling s'appliquent au placement OpenMP, aux 200 pas,
aux modes, aux types de sortie et aux cinq répétitions, soit 120 simulations.
Les résultats se trouvent dans `benchmarks/results/weak-scaling/`.
Les figures `figures/weak_scaling_snapshots.pdf` et
`figures/weak_scaling_sismograms.pdf` montrent les temps du solveur et du
workflow complet, puis l'efficacité faible du workflow `100 × T₁/Tₚ`.
L'efficacité idéale vaut 100 %. La dispersion est normalisée par la même
référence médiane à un thread pour chaque type de sortie et chaque mode.
Le nombre d'éléments par thread reste fixe. Le nombre de nœuds partagés
par thread peut varier légèrement et le nombre de récepteurs reste constant.

Avec `run_all.sh`, les figures se trouvent dans `benchmarks/figure/`, sous
la campagne correspondante. `--resume` reprend à la première paire incomplète.
Les CSV complets des anciennes campagnes permettent de régénérer leurs
figures de workflow. Pour lancer le nouveau protocole après une ancienne
série, démarrer une nouvelle série avec `run_all.sh` sans `--resume`.

## TP2 : raffinement spatial et condition CFL

Cette étude utilise les mesures TP1 comme référence et compare deux cadences
de sauvegarde lorsque le pas de temps diminue avec la taille du maillage :
tous les 20 pas ou toutes les 20 ms de temps physique. Les mesures et le modèle
de volume servent à extrapoler les coûts à 19 milliards de nœuds.

```sh
python3 scripts/benchmarks/scalability_model.py benchmarks/results/tp1
```

Utiliser un build CUDA Release et les mesures TP1 de la même machine. Les
résultats du rapport sont dans `benchmarks/results/tp2_scalability/`, dont
`extrapolation.csv` et les ajustements des lois de croissance.

## TP2 : coupes binaires de pression

L'option `--slice-bin` extrait un plan de nœuds existants et conserve les
pressions float32. `--slice-plane` sélectionne `xy`, `xz` ou `yz`, et
`--slice-position` indique la position physique du plan. Par défaut, le plan
est choisi près du milieu du domaine. Le solveur calcule toujours le champ 3D.

```sh
./build/bin/semproxy --ex 20 --ey 20 --ez 20 --order 2 \
  --mode ad-hoc --outputs snapshots --slice-bin --slice-plane xy \
  --slice-position 1000 --snap-time-interval 20 --snap-folder slices
python3 scripts/visualisation/visualize.py slices slices --out-dir figures
python3 scripts/benchmarks/compare_slices.py scripts/benchmarks/config.json
```

Le dossier de sortie contient `slice_mesh.bin` et `slice_<pas>.bin`.
La campagne compare l'extraction, les volumes, les écritures avec `fsync`,
les lectures et le rendu de trois instants communs. Les mesures du rapport
sont dans `benchmarks/results/tp2_slices/`.

## TP3 : visualisation des coupes (PPM et vidéo)

Coupe 2D du domaine, une image PPM tous les `--snap-time-interval` pas, puis
assemblage en vidéo (ffmpeg requis) :

```bash
./build/bin/semproxy --ex 40 --ey 40 --ez 40 --timemax 1.0 \
  --is-slices --slice-plane xy --snap-time-interval 10 --snap-folder slices
python3 scripts/visualisation/make_video.py slices --out propagation.mp4 --fps 10
```

`--slice-plane` vaut `xy`, `xz` ou `yz` ; `--slice-position` fixe la position du
plan (par défaut le milieu du domaine). Chaque pixel est interpolé
bilinéairement à partir des quatre nœuds voisins de la coupe.

Les images des coupes sont écrites en PPM binaire (P6) par défaut. L'option
`--ppm-format p3` produit le format texte (P3, environ 4 fois plus gros, mêmes pixels).
`scripts/benchmarks/compare_ppm_formats.py` mesure le coût des deux formats.

```sh
python3 scripts/benchmarks/compare_ppm_formats.py
python3 scripts/benchmarks/compare_ppm_workflows.py scripts/benchmarks/config.json
```

Le benchmark `scripts/benchmarks/compare_ppm_workflows.py` compare les images
P6 générées au cours de la simulation avec celles obtenues à partir de coupes
binaires relues après la simulation. Les deux chemins utilisent le même rendu
C++, le même plan XY, les mêmes instants et des images de 512 × 512 pixels.
Le lanceur compile aussi `render_slice_ppm`. Cinq paires par taille S, M et L
mesurent le temps du workflow complet et le volume écrit, avec `fsync`.
Les écarts de pixels sont enregistrés dans `pairs.csv` avant le nettoyage.
Les figures sont `ppm_workflow_times.pdf` et `ppm_workflow_volumes.pdf`.

## TP3 : compression sans perte et avec perte

Options (snapshots, même cadence `--snap-time-interval` que les autres sorties) :

| Commande | Effet |
|---|---|
| `--rle` | RLE sur les float32 bruts → `rle/snapshot_<pas>.rle`, `rle/rle_snapshots.csv` ; sismogrammes en ad-hoc → `rle/sismos.rle` |
| `--sismos-rle-only` | Écrit uniquement le format RLE des sismogrammes à la place de `sismos.bin` |
| `--quantize-bits 8\|16` | Quantification seule → `snaps/snapshot_<pas>.qbin` |
| `--quantize-bits 8\|16 --rle` | quantification puis RLE → `snaps/snapshot_<pas>.qbin` |
| `--quantize-bits 8\|16 --rle --rle-adaptive` | pour chaque snapshot, RLE seulement s'il est plus petit que les codes bruts (drapeau `encoding` de l'en-tête `.qbin`) |

Avec `--quantize-bits`, `snaps/quantized_snapshots.csv` donne pour chaque snapshot
l'encodage retenu, la taille du fichier, le taux (float32 / fichier) et les temps.

### Compression et qualité des données

La quantification utilise les extrema de chaque champ et des entiers non
signés sur 8 ou 16 bits. L'en-tête `.qbin` contient le nombre de bits,
l'encodage et les deux bornes float32. Le lecteur `scripts/snapshot_io.py`
reconstruit les pressions à partir des codes, avec ou sans RLE.

```sh
./build/bin/semproxy --ex 20 --ey 20 --ez 20 --order 2 \
  --outputs snapshots --quantize-bits 16 --rle --rle-adaptive \
  --snap-time-interval 20 --snap-folder snaps
python3 scripts/benchmarks/benchmark_compression.py scripts/benchmarks/config.json
python3 scripts/benchmarks/benchmark_quantization.py scripts/benchmarks/config.json
```

La première campagne mesure volumes, temps de compression, économies
d'écriture et surcoûts par rapport à une exécution sans sortie. La seconde
compare champs originaux et reconstruits issus de la même simulation, avec
RMSE et erreur maximale normalisées par max |p|, écarts des cinq statistiques
et variation totale des histogrammes. Les résultats du rapport se trouvent
dans `benchmarks/results/tp3_compression/` et `benchmarks/results/tp3_quantization/`.

Le lecteur `snapshot_io.py` accepte les snapshots quantifiés `.qbin`, y compris
les codes RLE. Les scripts usuels de statistiques et de visualisation recherchent
les champs bruts `.bin`. La campagne de quantification utilise le lecteur
directement pour évaluer la reconstruction. Les formats RLE autonomes float32
et sismogrammes disposent de mesures de compression, mais leur lecture n'est
pas intégrée aux scripts d'analyse usuels.

### Études RLE historiques

Étude hors ligne (taux par snapshot, ordres de parcours, différences, sismogrammes),
à lancer depuis la racine après l'exemple ad hoc avec `--is-snapshots` :

```sh
python3 scripts/benchmarks/rle_explore.py snapshots --sismos sismos.bin
```

Campagne de coût sur S, M et L (temps avec/sans compression, volumes) :

```sh
bash scripts/benchmarks/run_tp3_rle.sh
python3 scripts/benchmarks/summarize_tp3_rle.py
```

Tests unitaires du RLE : `clang++ -std=c++17 -O2 -Isrc/main/fe/include tests/test_rle.cpp -o test_rle && ./test_rle`.

### Campagne RLE : résultats (CREMI)

Mesures sur une machine du CREMI (24 cœurs, gcc 14, Kokkos/OpenMP Release,
`OMP_NUM_THREADS=8`), tailles 12 à 40 éléments par côté, 3 répétitions
(médiane), sorties dans `/tmp` (disque en mémoire). 
Résultats : `benchmarks/results/tp3-rle/summary.csv` ; les figures se
régénèrent avec `plot_tp3_rle.py` (commande ci-dessous).

```sh
OUT=/tmp/tp3rle bash scripts/benchmarks/run_tp3_rle.sh
python3 scripts/benchmarks/summarize_tp3_rle.py /tmp/tp3rle
python3 scripts/benchmarks/plot_tp3_rle.py /tmp/tp3rle/summary.csv --out figures
```

À la taille 40, le volume écrit est divisé par 4,7 en 8 bits avec RLE adaptatif
(3,6 en 8 bits seul, 1,8 en 8 bits avec RLE partout, 0,6 pour le RLE sur floats
bruts). La compression ajoute entre 0,3 % et 2,7 % du temps de calcul. Les
écritures vers `/tmp` sont quasi instantanées : le gain de temps d'écriture sur
un vrai disque n'est pas mesuré ici.

## TP3 : carte du maximum temporel de pression

`--peak-pressure` calcule le maximum de la valeur absolue de la pression pour
chaque nœud à tous les pas de temps, indépendamment de la cadence des snapshots.
Le champ final `peak_pressure.bin` est écrit avec `mesh.bin`. La campagne
mesure le coût de la carte, le volume et l'erreur de reconstruction à partir
de snapshots espacés de la même simulation.

```sh
./build/bin/semproxy --ex 20 --ey 20 --ez 20 --order 2 \
  --outputs snapshots --peak-pressure --is-snapshots \
  --snap-time-interval 20 --snap-folder peak
python3 scripts/visualisation/visualize.py peak peak --interval 20 --out-dir figures
python3 scripts/benchmarks/benchmark_peak.py scripts/benchmarks/compare_config.json
```

Les snapshots bruts de l'exemple servent à comparer la carte avec le résultat
sous-échantillonné. Pour produire uniquement la carte, utiliser
`--peak-pressure` sans `--is-snapshots`. Les résultats du rapport se trouvent
dans `benchmarks/results/tp3_peak_pressure/`.

## Rapport

Le rapport (LaTeX) est dans `report/main.tex` et sa version PDF exportée d'Overleaf dans `rapport.pdf`.
Les figures sont lues dans `benchmarks/figure/` : il faut donc compiler depuis la racine du dépôt :

```bash
./scripts/report/build_report.sh
```

Le PDF est produit dans `report/main.pdf` (ignoré par git).
