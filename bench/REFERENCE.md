# Machine et configurations de référence

Toutes les mesures du projet (TP1, TP2, TP3) sont faites sur la même machine et
les mêmes configurations, pour pouvoir les comparer.

## Machine

| | Valeur |
|---|---|
| Cluster | Plafrim |
| Nœud | contrainte Slurm `-C sirocco`, 1 nœud, `--exclusive` (bench.sh) |
| Ressources Slurm | 1 tâche, 4 CPU, 32 Go |
| CPU | *à remplir* (ligne `cpu` de `bench_env.txt`) |
| GPU | *à remplir* (ligne `gpu` de `bench_env.txt`) |
| `Kokkos_ARCH` | *à remplir* (affiché par bench.sh : `-> -DKokkos_ARCH_…=ON`) |
| Modules | `cmake/4.1.3`, `gcc-toolchain/12.5.0`, `cuda-toolkit/12.9.1` |
| Backend | Kokkos CUDA, mémoire unifiée (UVM) |

Les nœuds `sirocco` n'ont pas tous le même GPU : relever le nom du nœud
(`hostname` dans `bench_env.txt`) et réserver toujours le même si possible
(`sbatch -w <nœud> bench/bench.sh`).

## Configurations S, M, L

Maillages cubiques, ordre 2, domaine 2000 m × 2000 m × 2000 m
(valeurs par défaut de `bench/bench_stats.py`).

| Config | Éléments par direction | Nœuds | Snapshot (float32) |
|--------|------------------------|-------|--------------------|
| S | 40 | 81³ = 531 441 | 2,1 Mo |
| M | 70 | 141³ = 2 803 221 | 11,2 Mo |
| L | 100 | 201³ = 8 120 601 | 32,5 Mo |

Durée simulée 1,5 s, `dt` = 0,001 s (1500 pas), 3 répétitions par cas.

## Méthodologie (ce que fait `bench_stats.py`)

- Un petit run de chauffe (12³ éléments, 0,05 s) avant la série, sauf avec `--no-warmup`.
- Les répétitions sont entrelacées : tous les cas une fois, puis tous les cas une deuxième fois, etc.
- `bench_report.py` donne pour chaque cas la moyenne, l'écart-type (`*_std`) et le
  coefficient de variation (`cv_pct`).
- Scénario `dest` : mêmes runs avec sorties en local (`$TMPDIR`) et sur le stockage partagé.
- Dans le code : `Kokkos::fence()` avant chaque lecture du champ sur l'hôte et avant
  l'arrêt du chrono de calcul.
