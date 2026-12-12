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
sbatch bench/bench.sh                            # -> bench_results/<job>/
REPS=5 SIZES="S=40,M=70,L=100" sbatch bench/bench.sh
QUICK=1 sbatch bench/bench.sh                    # test rapide (maillages 8 / 10 / 12)
python3 bench/bench_scalability.py bench_results/<job>   # extrapolation (19 milliards de nœuds)
```

Les résultats à garder vont dans `results/` (voir `results/README.md`).

### Scripts d'analyse

| Dossier | Contenu |
|---------|---------|
| `analysis/` | analyses ad-hoc qui relisent les fichiers (`adhoc_*.py`), comparaison in-situ / ad-hoc (`compare_insitu.py`, `compare_stats.py`), figures de variance, lecture des champs `--stats` (`pnMax.py`) |
| `visu/` | visualisation 2D/3D des snapshots et des sismos |
| `bench/` | lancement des benchmarks, rapport, scalabilité |

Chaque script décrit ses arguments : `python3 analysis/<script>.py --help`.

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

