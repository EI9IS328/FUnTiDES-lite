# Résultats

Mesures et figures versionnées du projet. Les sorties brutes de la simulation
(`snapshots/`, `sismos/`, `slices/`, `insitu/`, `bench_results/`…) restent hors
du dépôt : on ne garde ici que ce qui sert au rapport.

## Organisation

Un dossier par campagne de mesures, nommé `<date>_<job Slurm>` :

```
results/
└── 2026-12-12_123456/
    ├── all.csv              une ligne par run
    ├── bench_config.json    tailles, scénarios, répétitions, durée simulée
    ├── bench_env.txt        nœud, CPU, GPU, commit mesuré
    ├── COMMIT_ARCHIVE       commit du dépôt au moment de l'archivage
    ├── runs/                métriques JSON de chaque run
    └── report/              figures et tableaux de bench_report.py et bench_scalability.py
```

Machine et configurations de référence : `bench/REFERENCE.md`.

## Campagnes

| Dossier | TP | Commit mesuré | Remarque |
|---------|----|---------------|----------|
|         |    |               |          |

## Ajouter une campagne

```sh
sbatch bench/bench.sh                              # écrit dans bench_results/<job>/
bench/archive_results.sh bench_results/<job>       # copie vers results/<date>_<job>/
git add results/<date>_<job>
```

Puis ajouter une ligne au tableau ci-dessus. Le script ne copie que les métriques,
la configuration et les figures, jamais les snapshots ni les sismos.
