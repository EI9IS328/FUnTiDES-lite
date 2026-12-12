# Résultats

Mesures et figures versionnées du projet. Les sorties brutes de la simulation
(`snapshots/`, `sismos/`, `slices/`, `insitu/`, `bench_results/`…) restent hors
du dépôt : on ne garde ici que ce qui sert au rapport.

## Organisation

Un dossier par campagne de mesures, nommé `<date>_<job Slurm>` :

```
results/
└── 2026-12-12_123456/
    ├── all.csv              une ligne par run (bench_stats.py)
    ├── bench_config.json    tailles, scénarios, répétitions, durée simulée
    ├── COMMIT               commit mesuré (git rev-parse --short HEAD)
    └── report/              figures produites par bench_report.py
```

## Configurations de référence

Plafrim, nœud `sirocco` (GPU, backend Kokkos CUDA). Maillages cubiques par défaut
de `bench/bench_stats.py` : S = 40, M = 70, L = 100 éléments par direction,
3 répétitions par cas. Garder les mêmes configurations et la même machine pour
le TP1, le TP2 et le TP3.

| Campagne | TP | Commit | Remarque |
|----------|----|--------|----------|
|          |    |        |          |

## Ajouter une campagne

```sh
sbatch bench/bench.sh                         # écrit dans bench_results/<job>/
D=results/$(date +%F)_<job>
mkdir -p $D
cp bench_results/<job>/all.csv bench_results/<job>/bench_config.json $D/
cp -r bench_results/<job>/report $D/
git rev-parse --short HEAD > $D/COMMIT
```

Puis ajouter une ligne au tableau ci-dessus.
