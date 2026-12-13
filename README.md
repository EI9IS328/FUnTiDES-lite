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

## Projet in-situ (ENSEIRB-MATMECA) : ajouts à `semproxy`

Cette branche ajoute à la simulation SEM les sorties du workflow ad-hoc (TP1),
les analyses in-situ (TP2) et des outils de mesure. Toutes les options sont
désactivées par défaut. Liste complète : `./bin/semproxy --help`.

Branche de référence du projet : `main` (le travail est fait sur des branches
puis fusionné par pull request).

### Compiler

Kokkos est un sous-module : le récupérer une fois après le clone.

```sh
git submodule update --init --recursive
```

**CPU (Kokkos OpenMP)** : `USE_KOKKOS=ON` active les backends Serial et OpenMP
(voir `cmake/KokkosConfig.cmake`) ; l'espace d'exécution par défaut est OpenMP.

```sh
mkdir build && cd build
cmake .. -DUSE_KOKKOS=ON -DCMAKE_BUILD_TYPE=Release
make -j
OMP_NUM_THREADS=8 ./bin/semproxy --ex 40 --ey 40 --ez 40
```

**GPU (Kokkos CUDA)** : il faut en plus `ENABLE_CUDA=ON` et l'architecture du
GPU, `-DKokkos_ARCH_<ARCH>=ON`. C'est la commande de `run_cuda.sh` et `bench/bench.sh` :

```sh
module load cmake/4.1.3 gcc-toolchain/12.5.0 cuda-toolkit/12.9.1   # Plafrim
mkdir build && cd build
cmake .. -DUSE_KOKKOS=ON -DENABLE_CUDA=ON -DUSE_VECTOR=OFF -DKokkos_ARCH_VOLTA70=ON
make
```

| `nvidia-smi --query-gpu=compute_cap --format=csv` | `Kokkos_ARCH_…` |
|---------------------------------------------------|-----------------|
| 6.0 / 6.1 | `PASCAL60` / `PASCAL61` |
| 7.0 / 7.5 | `VOLTA70` / `TURING75` |
| 8.0 / 8.6 / 8.9 | `AMPERE80` / `AMPERE86` / `ADA89` |
| 9.0 | `HOPPER90` |

`run_cuda.sh` et `bench/bench.sh` lisent la capacité du GPU du nœud et choisissent
l'architecture seuls (variable `KOKKOS_ARCH` pour forcer). Sur CPU, il n'y a pas de
transfert GPU ↔ hôte : les conclusions sur l'in-situ ne sont pas les mêmes, le
signaler dans les mesures.

### Sorties brutes (workflow ad-hoc)

| Option | Effet |
|--------|-------|
| `--snapshots` | écrit le champ de pression complet (`pnGlobal`) en binaire float32 |
| `--snap-interval N` | itérations entre deux snapshots (défaut 10) |
| `--snap-folder D` | dossier des snapshots (défaut `snapshots`) |
| `--sismos` | écrit les sismogrammes en fin de simulation |
| `--receivers-file F` | fichier texte, un récepteur par ligne : `x y z` (implique `--sismos`) |
| `--sismos-save=false` | garde les sismos en mémoire sans les écrire (pour l'in-situ seul) |
| `--sismo-folder D` | dossier des sismos (défaut `sismos`) |
| `--slice` | écrit un plan du champ, extrait sur le GPU |
| `--slice-axis x\|y\|z` | axe normal au plan (défaut `z`) |
| `--slice-coord C` | position du plan en m ; le plan de nœuds le plus proche est pris (défaut : milieu) |
| `--slice-interval N` | itérations entre deux slices (0 = `--snap-interval`) |
| `--slice-folder D` | dossier des slices (défaut `slices`) |
| `--stats` | champs nœud par nœud min / max / moyenne / médiane (`*_field.bin`) |
| `--stats-interval N` | itérations entre deux mises à jour (0 = `--snap-interval`) |
| `--stats-folder D` | dossier des champs `--stats` (défaut `stats`) |

Formats : float32 brut sans en-tête ; les formes et les coordonnées sont dans
`snapshots_meta.json`, `nodes.bin` et `sismos_meta.json`.

### Analyses in-situ

| Option | Effet |
|--------|-------|
| `--insitu-stats` | statistiques de Welford du champ et des sismos |
| `--insitu-where gpu\|host` | calcul sur GPU (`parallel_reduce`) ou sur l'hôte après copie |
| `--insitu-interval N` | itérations entre deux analyses (0 = `--snap-interval`) |
| `--insitu-pod-rank K` | POD en flux avec au plus K modes (0 = désactivée) |
| `--insitu-modes` | écrit aussi les modes POD |
| `--insitu-velocity` | vitesse de l'onde (rayon de la crête, temps d'arrivée) |
| `--insitu-sismo-svd` | valeurs singulières de la matrice des sismos |
| `--insitu-kmeans K` | k-means (K de 2 à 8) sur les cartes par nœud |
| `--insitu-maps` | cartes par nœud : max \|p\|, première arrivée, temps du pic |
| `--insitu-arrival-rel R` | seuil de première arrivée relatif au max courant (défaut 1e-3) |
| `--insitu-var-compare` | compare variance naïve, Welford et Welford + Chan |
| `--insitu-var-offsets L` | décalages ajoutés au champ pour ce test (ex. `0,1e3,1e5`) |
| `--insitu-folder D` | dossier des résultats in-situ |

### Mesures

| Option | Effet |
|--------|-------|
| `--metrics-file F` | temps (calcul, écriture, analyses) et volumes du run, en JSON |
| `--metrics-csv F` | ajoute le run comme une ligne de ce CSV |
| `--run-label L` | étiquette libre enregistrée dans les métriques |
| `--print-interval N` | itérations entre deux affichages de la solution (défaut 50, 0 = aucun ; `bench_stats.py` passe 0) |

### Formats de sortie

Tous les binaires sont bruts, sans en-tête, en little-endian. Les formes sont
dans le JSON qui accompagne chaque dossier.

| Fichier | Option | Type | Forme | Contenu |
|---------|--------|------|-------|---------|
| `snapshots/nodes.bin` | `--snapshots` | float32 | (nœuds, 3) | coordonnées x, y, z de chaque nœud, écrites une fois |
| `snapshots/snapshot_<it:05d>.bin` | `--snapshots` | float32 | (nœuds,) | pression à l'itération `it` |
| `snapshots/snapshots_meta.json` | `--snapshots` | JSON | | `nodes_shape`, `snapshot_shape`, `snapshot_pattern`, `snap_interval`, `dt`, `num_iterations`, `order`, `ex/ey/ez`, `lx/ly/lz` |
| `sismos/sismos.bin` | `--sismos` | float32 | (récepteurs, itérations) | ligne r = sismogramme du récepteur r |
| `sismos/sismos_meta.json` | `--sismos` | JSON | | `shape`, `layout`, `dt`, `receivers` (coordonnées) |
| `slices/slice_<it:05d>.bin` | `--slice` | float32 | (nœuds du plan,) | pression sur le plan à l'itération `it` |
| `slices/slice_indices.bin` | `--slice` | int32 | (nœuds du plan,) | indice de chaque nœud du plan dans un snapshot |
| `slices/slice_coords.bin` | `--slice` | float32 | (nœuds du plan, 3) | coordonnées des nœuds du plan |
| `slices/slice_meta.json` | `--slice` | JSON | | `axis`, `coord_requested`, `coord_actual`, `slice_nodes`, `snapshot_nodes`, `slice_pattern`, `slice_interval`, `dt`, `num_iterations`, maillage |
| `stats/pnMaxs_field.bin`, `pnMins_field.bin`, `pnMeans_field.bin`, `pnMedians_field.bin` | `--stats` | float32 | (nœuds,) | max, min, moyenne (sommée en double), médiane approchée, par nœud |
| `insitu/insitu_snapshot_stats.csv` | `--insitu-stats` | CSV | 1 ligne par analyse | `iteration,time_s,min,max,mean,var,skew,kurt_excess,energy,rms,max_abs,n_zero,min_nonzero_abs` |
| `insitu/insitu_sismo_stats.csv` | `--insitu-stats` | CSV | 1 ligne par récepteur | `receiver,x,y,z,distance`, mêmes statistiques, `peak_abs,t_peak,energy_dt` |
| `insitu/insitu_pod.json` | `--insitu-pod-rank` | JSON | | `rank`, `max_rank`, `sigma`, `total_energy`, `truncated_energy`, `snapshots_fed`, `interval_iterations`, `dt`, `n_nodes` |
| `insitu/insitu_pod_modes.bin` | `--insitu-modes` | float32 | (modes, nœuds) | modes POD |
| `insitu/insitu_velocity.json` | `--insitu-velocity` | JSON | | `snapshots` et `sismos` : `c_estimated`, `c_stderr`, `r2`… |
| `insitu/insitu_sismo_svd.json` | `--insitu-sismo-svd` | JSON | | `singular_values`, `svd_k99`, `n_receivers` |
| `insitu/insitu_map_maxabs.bin` | `--insitu-maps` | float32 | (nœuds,) | max \|p\| par nœud |
| `insitu/insitu_map_tfirst.bin`, `insitu_map_tpeak.bin` | `--insitu-maps` | int32 | (nœuds,) | itération de première arrivée (−1 si jamais atteinte) et du pic |
| `insitu/insitu_kmeans_labels.bin`, `insitu_kmeans.json` | `--insitu-kmeans` | int8 / JSON | (nœuds,) | classe de chaque nœud ; `k`, `sizes`, `centroids`, `features`, `inertia` |
| `insitu/insitu_variance_compare.csv` | `--insitu-var-compare` | CSV | 1 ligne par analyse et décalage | variances naïve / Welford / Welford + Chan, erreurs et temps |
| `--metrics-file` | | JSON | | temps (`t_compute_s`, `t_io_s`, `t_snapshots_s`…), volumes (`*_bytes`), paramètres du run, `label` |

Lecture en Python :

```python
import json, numpy as np
meta = json.load(open("snapshots/snapshots_meta.json"))
xyz = np.fromfile("snapshots/nodes.bin", np.float32).reshape(meta["nodes_shape"])
p = np.fromfile("snapshots/snapshot_00100.bin", np.float32)
sm = json.load(open("sismos/sismos_meta.json"))
s = np.fromfile("sismos/sismos.bin", np.float32).reshape(sm["shape"])
```

### Lancer sur Plafrim (nœud sirocco, CUDA)

Un run, avec snapshots et sismos (récepteurs lus dans `rcv.txt` à la racine,
sinon trois récepteurs par défaut) :

```sh
sbatch run_cuda.sh
EX=70 EY=70 EZ=70 SNAP_INTERVAL=20 sbatch run_cuda.sh
EXTRA_ARGS="--insitu-stats --insitu-pod-rank 16 --insitu-folder $PWD/insitu" sbatch run_cuda.sh
```

Benchmark complet des configurations S / M / L (40 / 70 / 100 éléments par direction,
3 répétitions), puis rapport et figures :

```sh
sbatch bench/bench.sh                            # -> bench_results/<job>/ (+ report/)
REPS=5 SIZES="S=40,M=70,L=100" sbatch bench/bench.sh
QUICK=1 sbatch bench/bench.sh                    # test rapide (maillages 8 / 10 / 12)
SCENARIOS="mesh slices" sbatch bench/bench.sh    # seulement certains scénarios
```

`bench.sh` compile, lance `bench/bench_stats.py` (un JSON par run, puis `all.csv`)
puis appelle `bench_report.py` et `bench_scalability.py`. Le nœud, le CPU, le GPU
et le commit mesuré sont notés dans `bench_results/<job>/bench_env.txt`. Les scripts
Python se relancent seuls sur un dossier existant :

```sh
python3 bench/bench_stats.py --list                          # liste des cas, sans rien lancer
python3 bench/bench_report.py bench_results/<job>            # -> bench_results/<job>/report/
python3 bench/bench_scalability.py bench_results/<job>       # extrapolation à 19 milliards de nœuds
```

Machine et configurations de référence : `bench/REFERENCE.md`. Archiver une
campagne dans `results/` : `bench/archive_results.sh bench_results/<job>`.

### Scripts d'analyse

Dépendances Python : `pip install -r requirements.txt` (numpy, matplotlib,
seaborn, pyvista). Les exemples supposent un run lancé avec
`--snapshots --sismos --slice --stats --insitu-folder insitu …` dans le dossier
courant ; `analyse_adhoc/` est le dossier de sortie des analyses ad-hoc.

**Analyses ad-hoc (TP2, `analysis/`)** : elles relisent les fichiers et
chronomètrent séparément lecture, calcul et tracé.

```sh
python3 analysis/adhoc_histograms.py --snap-dir snapshots --sismo-dir sismos --out analyse_adhoc
python3 analysis/adhoc_ml.py         --snap-dir snapshots --sismo-dir sismos --out analyse_adhoc
python3 analysis/adhoc_slices.py     --snap-dir snapshots --slice-dir slices --out analyse_adhoc
python3 analysis/adhoc_variance.py   --snap-dir snapshots --out analyse_adhoc
python3 analysis/adhoc_sismos.py     --sismo-dir sismos --out analyse_sismos
```

`adhoc_sismos.py` écrit aussi `ml_results.json` : lui donner un autre `--out`
que `adhoc_ml.py`, sinon il écrase les résultats dont `compare_insitu.py` a besoin.

**Comparaisons in-situ / ad-hoc :**

```sh
python3 analysis/compare_insitu.py --insitu-dir insitu --adhoc-dir analyse_adhoc \
        --snap-dir snapshots --interval <snap-interval>     # -> insitu/insitu_vs_adhoc.json
python3 analysis/compare_stats.py --snap-dir snapshots --stats-dir stats   # champs --stats
python3 analysis/plot_variance_compare.py \
        --adhoc analyse_adhoc/variance_compare_snapshots.csv \
        --insitu insitu/insitu_variance_compare.csv --out analyse_adhoc
python3 analysis/pnMax.py stats/pnMaxs_field.bin                   # aperçu d'un champ --stats
```

**Visualisation (TP1, `visu/`)** : premiers scripts du TP1, gardés pour
l'historique. Ils ont des valeurs écrites en dur (2 050 401 nœuds, 3 sismos de
1499 pas, chemins `snapshots/` et `../sismos/`) et ne marchent que pour ce cas ;
pour un autre maillage, utiliser les scripts de `analysis/`.

```sh
python3 visu/visualization.py ../snapshots/snapshot_00100.bin 2d   # ou 3d (pyvista)
python3 visu/descriptive_statistics.py --snapshot-dir snapshots
```

Chaque script de `analysis/` et `bench/` décrit ses arguments avec `--help`.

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

