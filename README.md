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

### Step 1: Compile and Install

```sh
mkdir build
cd build
cmake ..
make install
```

By default, this builds the applications in sequential mode using `std::vector`.
Both SEM and FD applications are compiled.

### Step 2: Run Examples

```sh
# Run SEM simulation with 100 x 100 x 100 elements
./src/main/semproxy -ex 100

# Run FD simulation
./src/main/fdproxy
```

---

## CMake Options

The following options can be used to configure your build:

| Option                 | Description                                                                 |
|------------------------|-----------------------------------------------------------------------------|
| `COMPILE_FD`           | Enable compilation of the FD proxy (default: ON)                            |
| `COMPILE_SEM`          | Enable compilation of the SEM proxy (default: ON)                           |
| `ENABLE_CUDA`          | Enable CUDA backend (used by Kokkos)                                        |
| `ENABLE_PYWRAP`        | Enable Python bindings via pybind11 (experimental)                          |
| `USE_KOKKOS`           | Enable Kokkos support (serial by default, CUDA/OpenMP with flags)           |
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

## Lancement complet des mesures TP2

Depuis la racine, après activation de votre environnement Python :

```sh
bash scripts/benchmarks/run_tp2.sh
```

Le script ne prend aucun argument. La campagne complète nécessite CMake avec
l'option `--fresh`, Make, un compilateur C++, NumPy/Matplotlib, le sous-module
Kokkos, le toolkit
CUDA (`nvcc`) et un GPU NVIDIA accessible (`nvidia-smi`). Il vérifie les
prérequis, les chemins des exécutables dans les quatre JSON et les ressources
CPU avant le nettoyage. Aucune dépendance n'est installée automatiquement.

Il supprime `build/` **une seule fois, au début**, compile `semproxy` en
Release/Kokkos/OpenMP, puis exécute strong scaling et weak scaling. Il
reconfigure ensuite **le même dossier `build/`** avec `cmake --fresh` pour
Release/Kokkos/CUDA, recompile, puis lance la comparaison ad-hoc/in-situ et les
extrema CPU/GPU. `--fresh` réinitialise le cache et les métadonnées CMake pour
changer de compilateur ; le dossier `build/` n'est pas supprimé une deuxième
fois. Il n'y a aucun sous-dossier de compilation `build/openmp/` ou
`build/cuda/` ; les quatre JSON utilisent `../../build/bin/semproxy`.
Les campagnes sont successives ; une erreur interrompt le lancement.
Compilation, nettoyage et contrôles sont hors des chronomètres des mesures.
À la fin, `build/bin/semproxy` utilise CUDA. Aucun fichier CMake n'est modifié.

Les paramètres restent dans les quatre JSON de `scripts/benchmarks/`. Pour le workflow
CUDA, `OMP_NUM_THREADS` est conservé s'il est défini, sinon il vaut 1 ; les
bibliothèques numériques sont limitées à un thread. Les pilotes strong/weak
définissent leurs pools de simulation. Chaque campagne OpenMP réalise 30 essais
avec 200 pas et cinq répétitions pour chacun des six nombres de threads.
Le strong scaling conserve le maillage `60 × 60 × 60`. Le weak scaling
conserve 8 000 éléments par thread. L'estimation du pic brut se calcule avec
`python3 scripts/benchmarks/estimate_tp2_storage.py`.

**Après chaque essai ad-hoc analysé, contrôlé et enregistré dans les CSV**, seuls
ses `snapshots/snapshot_<pas>.bin` et `snapshots/mesh.bin`, ou son `sismos.bin`,
sont supprimés. Pour les
essais chronométrés de `compare.py`, le contrôle de la paire ad-hoc/in-situ
précède la suppression. Les JSON, CSV, configurations, logs et figures restent
disponibles. Un échec avant cette étape conserve les binaires pour diagnostic.
Le nettoyage est hors des chronomètres et les volumes enregistrés restent les
volumes réellement **écrits**, pas le volume restant après suppression.
Les figures TP2 utilisent les statistiques et mesures conservées ; pour refaire
une autre analyse des champs bruts ou une visualisation spatiale, il faudra
relancer la simulation.

Avant chaque essai, le pilote contrôle le volume actuel de `build/` et des
dossiers des quatre campagnes, ajoute le brut prévu et **1 GB de réserve**
pour les nouveaux rapports et la gestion du stockage, puis refuse de lancer
l'essai si le total dépasse **20 GB** ou si l'espace libre ne suffit pas.
Le contrôle du brut prévoit un pas supplémentaire pour les arrondis float32.
Le lanceur vérifie aussi le pic nominal avant son nettoyage initial.
Ces contrôles sont prévisionnels, sans quota du système de fichiers : une autre
application qui remplit le disque peut encore provoquer une erreur d'écriture.

Les quatre dossiers de sortie sont fixes, sans date :

```text
benchmarks/results/
├── strong-scaling/
├── weak-scaling/
├── ad-hoc-vs-in-situ-cuda/
└── extrema-cpu-vs-gpu/
```

Chaque dossier contient `figures/`, ses CSV, sa configuration, l'environnement
et les fichiers des essais. **À chaque relance, l'ancienne campagne concernée
est entièrement remplacée juste avant sa nouvelle exécution.** Ses anciens
fichiers sont supprimés pour éviter de mélanger des essais de configurations
différentes. Les nouveaux résultats restent disponibles après l'exécution.
Les autres dossiers de résultats sont conservés. Les noms restent fixes.
Le lanceur refuse les liens symboliques pour `build/`, `results/` et les
quatre dossiers ciblés. Lancés directement, les scripts Python refusent aussi
un dossier de campagne déjà existant.

Pour estimer le stockage avant de lancer, sans GPU ni compilation :

```sh
python3 scripts/benchmarks/estimate_tp2_storage.py
```

Cet outil lit les quatre JSON et affiche une ligne par configuration : volume
cumulé des snapshots et sismogrammes écrits, leur total, et le pic brut
temporaire. Le volume des snapshots inclut les maillages, chacun écrit une
fois par essai ad-hoc. La somme des volumes écrits inclut les répétitions et les sorties
de précision de `compare.py` ; elle peut dépasser 20 GB puisque les binaires
sont supprimés progressivement. Le pic global est le maximum des quatre pics,
pas leur somme. Les pics bruts excluent JSON, CSV, logs, figures et `build/`,
qui sont pris en compte par les contrôles pendant l'exécution.
Le zéro de la campagne CPU/GPU signifie zéro donnée brute ; ses statistiques
et figures occupent aussi du stockage. Les arrondis float32 du simulateur
peuvent légèrement modifier le nombre réel de pas et le volume.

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
du pas est conservé dans le nom du fichier. Pour vérifier les lecteurs sans
lancer de simulation :

```sh
python3 -B -m unittest discover -s tests -p test_snapshot_io.py -v
```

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

`--cases` defaults to S M L; `--data` defaults to both independent campaigns.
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

Snapshots also get one in-situ reference at every step, then actual ad-hoc
outputs for each configured precision interval. The first timed ad-hoc trial is
reused at the timing cadence. These extra runs are excluded from timing medians.
The script prints the simulation count and estimated raw snapshot storage;
saving at k=1 can require substantial space. With default configuration, group S
and both data types run 25 simulations (20 timing + 5 precision).

The fixed `benchmarks/results/ad-hoc-vs-in-situ-<backend>/` directory contains
independent runs, logs, configuration/environment copies and progressive CSV
files. `<backend>` is the actual backend, such as `cuda`, `openmp` or `vector`:

- `runs.csv`: every timed run; `summary.csv`: medians by type, size and mode.
- `validation.csv`: paired statistics and absolute differences, without an
  arbitrary acceptance threshold. Invalid files/metadata still cause an error.
- `precision.csv`: actual snapshot peaks and temporal means for each k and the
  in-situ reference; not a physical exact solution.

After all measurements, the script puts SVGs in the campaign's `figures/`
subdirectory. CSVs and `statistics.html` remain at the campaign root:

- `costs_snapshots.svg`, `costs_sismograms.svg`: log time axis, separate raw
  write, raw read, statistics calculation and statistics JSON write curves.
  Zero raw in-situ I/O is stated explicitly and omitted from the log axis.
- `total_snapshots.svg`, `total_sismograms.svg`: actual complete workflow times
  from the independent campaigns, including physics and all result writes.
- `writes.svg`: grouped bars, rows for snapshots/signals, columns for total
  write time and volume (raw + statistics). Values are labelled above bars.
- `peak_evolution_n*.svg`: in-situ maximum absolute pressure at every step versus
  actual ad-hoc sample points. No additional error-curve figure.
- `statistics.html`: four tables: full time/storage, operation medians, snapshot
  quality by cadence, and per-receiver statistical values from the first trial.
  It contains no figures and is generated once, outside the timed workflows.

Performance figures display medians only. Raw individual results remain in CSV.
Different Python/NumPy and C++/Kokkos implementations affect analysis costs;
GPU/host transfer times are not isolated. Disk caches are not explicitly
controlled. Logs, metric files and reporting artifacts are excluded from data
volume totals. The referenced measurement-methodology annex is absent from
the supplied `doc/` files. Compilation and actual backend execution remain to
be checked locally.

## Comparaison des extrema CPU hôte / GPU

Le code est fourni ; la compilation et la validation CUDA restent à effectuer
sur la machine GPU. Les vérifications locales ne constituent pas une mesure GPU.

```sh
python3 scripts/benchmarks/compare.py scripts/benchmarks/cpu_gpu_config.json --compare-cpu-gpu --cases S M L
```

Le fichier dédié contient seulement exécutable, tailles, répétitions et paramètres
physiques. Le pilote lance deux chemins in-situ sur le même exécutable CUDA :
`--extrema-backend cpu` (parcours séquentiel après mise à disposition sur l'hôte)
et `--extrema-backend kokkos` (réduction GPU et retour des résultats).
Seuls les extrema changent de lieu de calcul, pas l'onde ni moyenne/variance.
Sans l'option C++ expérimentale, le traitement habituel reste automatique.
Kokkos/OpenMP permet de vérifier les chemins localement après compilation,
mais le pilote `--compare-cpu-gpu` exige CUDA et refuse de le présenter comme GPU.

Pour trois tailles et cinq répétitions, 30 simulations sont lancées, sans
snapshots bruts. Le dossier `results/extrema-cpu-vs-gpu/` contient
`runs.csv`, `summary.csv`, `extrema.csv`, `cpu_gpu.html`,
la configuration, l'environnement et les fichiers de chaque essai.
La figure de comparaison est dans `figures/`.
La génération du rapport et des figures est hors des chronomètres.

## Strong scaling Kokkos/OpenMP

Cette expérience mesure le calcul sur un maillage fixe de `60 × 60 × 60` éléments.
Elle utilise un build Release avec Kokkos/OpenMP et fait varier le nombre
de threads de 1 à 6. Les paramètres `timemax = 0.2` et `dt = 0.001` donnent
200 pas par essai. Chaque nombre de threads est testé cinq fois. Le parcours
est inversé une répétition sur deux.

Depuis la racine du projet, avec NumPy et Matplotlib disponibles :

```sh
python3 scripts/benchmarks/strong_scaling.py scripts/benchmarks/strong_scaling_config.json
```

Le pilote configure le solveur pour mesurer le calcul sans snapshots,
interpolation aux récepteurs ni statistiques. La figure utilise le temps de
calcul par pas issu de `metrics.json`. Le temps mural du processus complet
est également enregistré dans `runs.csv`.

Le champ `cpu_ids` contient les identifiants des processeurs logiques à
utiliser, dans l'ordre souhaité, avec un seul identifiant par cœur physique.
Pour un processeur hybride, sélectionner des cœurs du même type dans
l'affinité disponible. Pour chaque valeur de `p`, le pilote utilise les `p`
premiers identifiants et fixe l'affinité du processus avec `taskset`.
Une liste vide utilise les cœurs accessibles avec
`OMP_PLACES=cores` et `OMP_PROC_BIND=close`. Les réglages OpenMP figurent dans
`environment.json` et les affinités affichées par OpenMP dans les
`openmp_affinity.json` de chaque essai. À un thread avec `cpu_ids` renseigné,
le pilote peut relever le CPU de la commande `taskset` si OpenMP ne l'affiche pas.

`benchmarks/results/strong-scaling/` contient `runs.csv`, `summary.csv`
et `figures/strong_scaling.svg`. La courbe représente
`T₁/Tₚ`, le rapport entre le temps médian à un thread et celui à `p`
threads. La bande min–max utilise la même référence médiane à un thread.
La droite idéale vaut `p`. Les cinq essais sont conservés dans le CSV et
les 200 pas comprennent les premiers pas de chaque exécution.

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

Les règles du strong scaling s'appliquent au placement OpenMP, aux 200 pas
et aux cinq répétitions. Les résultats se trouvent dans
`benchmarks/results/weak-scaling/`. La figure `figures/weak_scaling.svg`
affiche l'efficacité `100 × T₁/Tₚ` et la dispersion min–max normalisée par
la même référence. L'efficacité idéale vaut 100 %.

Avec `run_all.sh`, les figures se trouvent dans `benchmark/figure/`, sous
la campagne correspondante. `--resume` reprend au premier essai manquant.
Les CSV complets des anciennes campagnes permettent de régénérer leurs
figures de workflow. Pour lancer le nouveau protocole après une ancienne
série, démarrer une nouvelle série avec `run_all.sh` sans `--resume`.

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

## TP3 : compression sans perte RLE

Options (snapshots, même cadence `--snap-time-interval` que les autres sorties) :

| Commande | Effet |
|---|---|
| `--rle` | RLE sur les float32 bruts → `rle/snapshot_<pas>.rle`, `rle/rle_snapshots.csv` ; sismogrammes en ad-hoc → `rle/sismos.rle` |
| `--quantize-bits 8\|16 --rle` | quantification puis RLE → `snaps/snapshot_<pas>.qbin` |
| `--quantize-bits 8\|16 --rle --rle-adaptive` | pour chaque snapshot, RLE seulement s'il est plus petit que les codes bruts (drapeau `encoding` de l'en-tête `.qbin`) |

Avec `--quantize-bits`, `snaps/quantized_snapshots.csv` donne pour chaque snapshot
l'encodage retenu, la taille du fichier, le taux (float32 / fichier) et les temps.

Étude hors ligne (taux par snapshot, ordres de parcours, différences, sismogrammes),
à lancer dans le dossier d'une exécution ad-hoc avec `--is-snapshots` :

```sh
python3 scripts/benchmarks/rle_explore.py snaps --sismos sismos.bin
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
