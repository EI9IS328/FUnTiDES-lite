#!/usr/bin/env python3
"""Print reproducible Markdown tables for the report from saved benchmark results."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from common import CASES, PROJECT_ROOT, get_sizes, summarize
from estimate_storage import sample_count
from scalability_model import extrapolate, scaling_exponents


def read_csv(root, campaign, filename="runs.csv"):
    with (root / campaign / filename).open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError(f"Tableau vide : {campaign}/{filename}")
    return rows


def read_json(root, campaign, filename):
    return json.loads((root / campaign / filename).read_text(encoding="utf-8"))


def select(rows, **criteria):
    return [row for row in rows if all(row.get(key) == str(value) for key, value in criteria.items())]


def numbers(rows, metric):
    values = [float(row[metric]) for row in rows]
    if not values or not all(map(math.isfinite, values)):
        raise ValueError(f"Mesures absentes ou non finies : {metric}")
    return values


def fmt(value):
    return f"{value:.5g}" if isinstance(value, float) else str(value)


def med(rows, metric, scale=1):
    return median(numbers(rows, metric)) * scale


def dispersion(values, scale=1):
    values = [value * scale for value in values]
    return f"{fmt(median(values))} [{fmt(min(values))}, {fmt(max(values))}]"


def measured(rows, metric, scale=1):
    return dispersion(numbers(rows, metric), scale)


def trials(rows, repetitions, **criteria):
    group = select(rows, **criteria)
    if sorted(int(row["repeat"]) for row in group) != list(range(1, repetitions + 1)):
        raise ValueError(f"Répétitions manquantes ou dupliquées : {criteria}")
    return group


def paired_values(reference, treatment, metric, operation):
    # Pair by repetition before computing any aggregate.
    left = {row["repeat"]: float(row[metric]) for row in reference}
    right = {row["repeat"]: float(row[metric]) for row in treatment}
    if left.keys() != right.keys() or not left:
        raise ValueError(f"Paires incompatibles pour {metric}")
    return [operation(value, right[repeat]) for repeat, value in left.items()]


def gain(reference, treatment, metric):
    return dispersion(paired_values(reference, treatment, metric, lambda a, b: 100 * (a - b) / a))


def overhead(reference, treatment, metric):
    return dispersion(paired_values(reference, treatment, metric, lambda a, b: 100 * (b / a - 1)))


def table(title, columns, rows, source):
    def cells(values):
        return " | ".join(fmt(value).replace("|", r"\|") for value in values)

    print(f"\n## {title}\n")
    print("| " + cells(columns) + " |")
    print("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        print("| " + cells(row) + " |")
    print(f"\n**Source** `{source}`.")


def protocol_tables(root, config):
    env = read_json(root, "tp1", "environment.json")
    table("Environnement expérimental", ("Paramètre", "Valeur"), [
        ("Machine", env["machine"]), ("CPU", env["cpu_model"]), ("GPU", env["gpu"]),
        ("RAM (Gio)", env["ram_bytes"] / 2**30), ("Système de fichiers", env["filesystem"]),
        ("Version mesurée", env["git_commit"]), ("Compilation", env["build"]["CMAKE_BUILD_TYPE"]),
        ("GPU sélectionné", env["CUDA_VISIBLE_DEVICES"]), ("Répétitions", config["repetitions"]),
    ], "tp1/environment.json et config.json")
    params = config["parameters"]
    steps = sample_count(params)
    fields = len(range(0, steps, params["snap-time-interval"]))
    receivers = (root / "tp1/receivers.txt").read_text(encoding="utf-8").splitlines()
    print(f"\nDomaine : {params['lx']} × {params['ly']} × {params['lz']} m. "
          f"{sum(bool(line.strip()) for line in receivers)} récepteurs. "
          f"Durée physique demandée : {params['timemax']} s. "
          f"Intervalle de sortie : {params['snap-time-interval']} pas.")
    table("Configurations de référence", ("Cas", "N", "Éléments", "Nœuds", "Ordre", "dt (s)", "Pas", "Snapshots"),
          [(case, n, n**3, (params["order"] * n + 1)**3, params["order"], params["dt"], steps, fields)
           for case, n in get_sizes(config, CASES)], "tp1/config.json")
    settings = read_json(root, "tp2_protocol", "protocol.json")
    reps = settings["repetitions"]
    raw = read_csv(root, "tp2_protocol", "overhead_runs.csv")
    off = trials(raw, reps, phase_timers="False")
    on = trials(raw, reps, phase_timers="True")
    uvm = read_csv(root, "tp2_protocol", "uvm_steps.csv")
    differences = [median(numbers(select(uvm, repeat=i), "difference_ms")) for i in range(1, reps + 1)]
    table("Contrôle du protocole", ("Mesure", "Médiane [min, max]"), [
        ("Temps sans chronomètres (s)", measured(off, "wall_seconds")),
        ("Temps avec chronomètres (s)", measured(on, "wall_seconds")),
        ("Surcoût des chronomètres (%)", overhead(off, on, "wall_seconds")),
        ("Surcoût du pas suivant un snapshot (ms)", dispersion(differences)),
    ], "tp2_protocol/overhead_runs.csv et uvm_steps.csv")
    table("VRAM échantillonnée", ("Cas", "Pic observé (Mio)", "Relevés du processus"),
          [(row["case"], row["observed_peak_mib"] or "Indisponible", row["samples"])
           for row in read_csv(root, "tp2_protocol", "vram.csv")], "tp2_protocol/vram.csv")
    print("\nLe pic échantillonné avec UVM ne représente pas la mémoire totale nécessaire à la simulation.")


def reference_tables(root, config):
    raw = read_csv(root, "tp1")
    reps = config["repetitions"]
    rows = []
    for case in CASES:
        group = trials(raw, reps, size=case)
        rows.append((case, measured(group, "workflow_seconds"), med(group, "compute_seconds"),
                     med(group, "snapshot_mb"), measured(group, "io_share_percent")))
    table("Référence ad-hoc", ("Cas", "Workflow (s)", "Solveur (s)", "Snapshots (Mo)", "Part des E/S (%)"), rows, "tp1/runs.csv")
    table("Coût des phases ad-hoc", ("Cas", "Initialisation (s)", "Écriture snapshots (s)", "fsync snapshots (s)", "Lecture snapshots (s)", "Statistiques (s)", "JSON avec fsync (s)"),
          [(case, *(med(trials(raw, reps, size=case), metric) for metric in (
              "initialization_seconds", "snapshot_write_seconds", "snapshot_fsync_seconds",
              "snapshots_read_seconds", "statistics_analysis_seconds", "statistics_persistence_seconds")))
           for case in CASES], "tp1/runs.csv")
    print(f"\nLe volume brut des sismogrammes est de {fmt(med(raw, 'sismogram_mb', 1000))} Ko par essai.")


def comparison_tables(root, config):
    raw = read_csv(root, "tp2_comparison")
    reps = config["repetitions"]
    times, volumes = [], []
    for data in ("snapshots", "sismograms"):
        label = "Snapshots" if data == "snapshots" else "Sismogrammes"
        for case in CASES:
            ad = trials(raw, reps, data=data, case=case, mode="ad-hoc")
            insitu = trials(raw, reps, data=data, case=case, mode="in-situ")
            times.append((label, case, measured(ad, "workflow_seconds"), measured(insitu, "workflow_seconds"), gain(ad, insitu, "workflow_seconds")))
            a, b = med(ad, "total_mb"), med(insitu, "total_mb")
            volumes.append((label, case, a, b, a / b))
    table("Comparaison des workflows", ("Données", "Cas", "Ad-hoc (s)", "In-situ (s)", "Gain apparié (%)"), times, "tp2_comparison/runs.csv")
    table("Volumes des workflows", ("Données", "Cas", "Ad-hoc (Mo)", "In-situ (Mo)", "Rapport ad-hoc/in-situ"), volumes, "tp2_comparison/runs.csv")
    precision = read_csv(root, "tp2_comparison", "precision.csv")
    table("Précision temporelle", ("Cas", "Intervalle k", "Instants analysés", "Perte du pic (%)", "Écart absolu de moyenne temporelle"),
          [(row["case"], row["interval_steps"], row["analyzed_snapshots"],
            float(row["peak_loss_percent"]) if row["peak_loss_percent"] else "Indéfinie",
            float(row["temporal_mean_absolute_error"])) for row in precision], "tp2_comparison/precision.csv")
    validation = read_csv(root, "tp2_comparison", "validation.csv")
    table("Validation numérique à cadence égale", ("Données", "Statistique", "Écart absolu médian", "Écart absolu maximal"),
          [(data, statistic, med(select(validation, data=data, statistic=statistic), "absolute_error"),
            max(numbers(select(validation, data=data, statistic=statistic), "absolute_error")))
           for data in ("snapshots", "sismograms") for statistic in sorted({row["statistic"] for row in validation})],
          "tp2_comparison/validation.csv")
    raw = read_csv(root, "tp2_cpu_gpu")
    rows = []
    for case in CASES:
        cpu = trials(raw, reps, case=case, backend="cpu")
        gpu = trials(raw, reps, case=case, backend="kokkos")
        rows.append((case, measured(cpu, "total_seconds", 1000), measured(gpu, "total_seconds", 1000),
                     med(cpu, "total_seconds") / med(gpu, "total_seconds"), med(cpu, "input_bytes", 1e-6), med(gpu, "result_bytes")))
    table("Extrema CPU/GPU, transferts compris", ("Cas", "CPU (ms)", "GPU (ms)", "Rapport des temps médians", "Champ vers CPU (Mo)", "Résultat GPU vers hôte (octets)"), rows, "tp2_cpu_gpu/runs.csv")
    print("\nLes volumes de copie explicite excluent les migrations UVM implicites.")


def scalability_tables(root, config):
    rows = []
    for campaign, weak in (("tp2_strong_scaling", False), ("tp2_weak_scaling", True)):
        raw = read_csv(root, campaign)
        settings = read_json(root, campaign, "config.json")
        reps = settings["repetitions"]
        threads = max(int(row["threads"]) for row in raw)
        for data in ("snapshots", "sismograms"):
            for mode in ("ad-hoc", "in-situ"):
                base = trials(raw, reps, data=data, mode=mode, threads=1)
                group = trials(raw, reps, data=data, mode=mode, threads=threads)
                ratio = med(base, "workflow_seconds") / med(group, "workflow_seconds")
                rows.append(("Faible" if weak else "Forte", data, mode, threads,
                             med(base, "workflow_seconds"), measured(group, "workflow_seconds"),
                             "—" if weak else ratio, 100 * ratio / (1 if weak else threads)))
    table("Scalabilité OpenMP des workflows", ("Étude", "Données", "Mode", "Threads", "T1 (s)", "Tp (s)", "Accélération forte", "Efficacité (%)"), rows, "tp2_strong_scaling/runs.csv et tp2_weak_scaling/runs.csv")
    raw = read_csv(root, "tp2_scalability")
    reference = read_csv(root, "tp1")
    reps = config["repetitions"]
    baseline, medians, large = {}, {}, {}
    for _, n in get_sizes(config):
        baseline[n] = summarize(numbers(trials(reference, reps, elements=n), "compute_seconds"))
        for policy in ("fixed_steps", "fixed_time"):
            group = trials(raw, reps, elements=n, policy=policy)
            for metric in ("snapshot_bytes", "total_bytes", "compute_seconds", "pressure_persistence_seconds", "mesh_persistence_seconds"):
                medians[n, policy, metric] = med(group, metric)
            if n == config["sizes"]["L"]:
                large[policy] = {key: float(group[0][key]) for key in ("nodes", "sample_count", "mesh_bytes", "total_bytes")}
                large[policy]["elements"] = n
    exponents = list(scaling_exponents(baseline, medians))
    table("Modèle de scalabilité", ("Métrique", "Politique", "Exposant théorique", "Exposant mesuré", "R² log-log"),
          [(x["metric"], x["policy"], x["theoretical_exponent"], x["measured_exponent"], x["r2_log_log"]) for x in exponents], "tp1/runs.csv et tp2_scalability/runs.csv")
    projected = list(extrapolate(config, large, medians))
    table("Extrapolation à 19 milliards de nœuds", ("Politique", "Pas", "Snapshots", "Volume total (To)", "Calcul (h)", "Persistance (h)"),
          [(x["policy"], x["sample_count"], x["snapshot_count"], x["total_bytes"] / 1e12,
            x["estimated_compute_seconds"] / 3600, x["estimated_persistence_seconds"] / 3600) for x in projected], "tp2_scalability/runs.csv et modèle scalability_model.py")
    print("\nHypothèse : débits mesurés sur L constants, hors contraintes de mémoire et communications distribuées.")


def slice_tables(root, config):
    raw = read_csv(root, "tp2_slices")
    reps = config["repetitions"]
    rows = []
    for case in CASES:
        full = trials(raw, reps, case=case, kind="snapshots")
        cut = trials(raw, reps, case=case, kind="slices")
        rows.append((case, med(full, "volume_mb"), med(cut, "volume_mb"),
                     dispersion(paired_values(full, cut, "persistence_seconds", lambda a, b: a - b)),
                     med(cut, "extraction_seconds"), dispersion(paired_values(full, cut, "workflow_seconds", lambda a, b: a - b))))
    table("Slices face aux snapshots complets", ("Cas", "Volume 3D (Mo)", "Volume 2D (Mo)", "Écriture économisée (s)", "Extraction (s)", "Gain workflow (s)"), rows, "tp2_slices/runs.csv")


def compression_tables(root, config):
    raw = read_csv(root, "tp3_compression")
    reps = config["repetitions"]
    rows, signals = [], []
    settings = ("none", "raw", "raw_rle", "q8", "q8_rle", "q8_adaptive", "q16", "q16_rle", "q16_adaptive")
    for case in CASES:
        base = trials(raw, reps, case=case, setting="none")
        for setting in settings:
            group = trials(raw, reps, case=case, setting=setting)
            rows.append((case, setting, med(group, "file_bytes", 1e-9), measured(group, "total_s"),
                         "—" if setting == "none" else med(group, "pressure_ratio"), overhead(base, group, "total_s"),
                         "—" if setting == "none" else measured(group, "net_saved_s")))
        for setting in ("sismo_raw", "sismo_rle"):
            group = trials(raw, reps, case=case, setting=setting)
            signals.append((case, setting, med(group, "file_bytes", 1e-3), measured(group, "total_s")))
    table("Compression des snapshots", ("Cas", "Format", "Volume (Go)", "Temps total (s)", "Ratio des champs", "Surcoût vs sans sortie (%)", "Gain net compression (s)"), rows, "tp3_compression/runs.csv")
    print("\nLe gain net représente l'écriture économisée hors maillage, diminuée des temps de préparation, de quantification et d'encodage.")
    print("\nLe RLE float32 seul ne sauvegarde pas le maillage. Les écritures sont mesurées jusqu'à fermeture, sans fsync.")
    table("Compression des sismogrammes", ("Cas", "Format", "Volume (Ko)", "Temps total (s)"), signals, "tp3_compression/runs.csv")
    raw = read_csv(root, "tp3_quantization", "per_field.csv")
    rows = []
    for case in CASES:
        for bits in (8, 16):
            group = select(raw, case=case, bits=bits)
            params = config["parameters"]
            expected = range(0, sample_count(params), params["snap-time-interval"])
            if sorted(int(row["timestep_index"]) for row in group) != list(expected):
                raise ValueError(f"Champs manquants ou dupliqués pour {case}, {bits} bits")
            extrema = max(float(row[metric]) for row in group for metric in (
                "absolute_difference_minimum_pressure", "absolute_difference_maximum_pressure", "absolute_difference_maximum_absolute_pressure"))
            rows.append((case, bits, len(group), measured(group, "normalized_rmse", 100),
                         max(numbers(group, "normalized_maximum_absolute_error")) * 100,
                         max(numbers(group, "histogram_tv")) * 100, extrema))
    table("Qualité de la quantification", ("Cas", "Bits", "Champs", "RMSE normalisée (%)", "Pire erreur max normalisée (%)", "Pire TV histogramme (%)", "Écart maximal des extrema"), rows, "tp3_quantization/per_field.csv")
    print("\nLa dispersion de qualité est temporelle, calculée sur les champs d'une simulation pour chaque taille et précision.")
    table("Impact de la quantification sur les moments", ("Cas", "Bits", "Écart moyenne / max |p| (%)", "Écart variance / max |p|² (%)"),
          [(case, bits, measured(select(raw, case=case, bits=bits), "normalized_mean_change", 100),
            measured(select(raw, case=case, bits=bits), "normalized_variance_change", 100))
           for case in CASES for bits in (8, 16)], "tp3_quantization/per_field.csv")


def advanced_tables(root, config):
    reps = config["repetitions"]
    raw = read_csv(root, "tp3_ppm_formats")
    rows = []
    for case, n in get_sizes(config, CASES):
        base = trials(raw, reps, size=n, setting="none")
        for setting in ("p3", "p6"):
            group = trials(raw, reps, size=n, setting=setting)
            rows.append((case, setting.upper(), med(group, "volume_mb"), measured(group, "production_seconds"),
                         overhead(base, group, "total_seconds")))
    table("Formats PPM", ("Cas", "Format", "Volume (Mo)", "Production (s)", "Surcoût (%)"), rows, "tp3_ppm_formats/runs.csv")
    raw = read_csv(root, "tp3_ppm_workflows")
    rows = []
    for case in CASES:
        ad = trials(raw, reps, case=case, mode="ad-hoc")
        insitu = trials(raw, reps, case=case, mode="in-situ")
        rows.append((case, measured(ad, "workflow_seconds"), measured(insitu, "workflow_seconds"),
                     gain(ad, insitu, "workflow_seconds"), 100 * (1 - med(insitu, "total_bytes") / med(ad, "total_bytes"))))
    table("Workflows P6", ("Cas", "Ad-hoc (s)", "In-situ (s)", "Gain temporel (%)", "Réduction du volume (%)"), rows, "tp3_ppm_workflows/runs.csv")
    pixels = read_csv(root, "tp3_ppm_workflows", "pairs.csv")
    table("Validation des images P6", ("Cas", "Pixels différents (%)", "Écart maximal de canal RGB"),
          [(case, measured(trials(pixels, reps, case=case), "different_pixel_percent"),
            max(numbers(select(pixels, case=case), "maximum_channel_error"))) for case in CASES],
          "tp3_ppm_workflows/pairs.csv")
    raw = read_csv(root, "tp2_histogram")
    peak = read_csv(root, "tp3_peak_pressure")
    accuracy = read_csv(root, "tp3_peak_pressure", "precision.csv")
    rows, maps = [], []
    for case in CASES:
        base = trials(raw, reps, case=case, kind="baseline")
        hist = trials(raw, reps, case=case, kind="histogram")
        before = trials(peak, reps, case=case, kind="baseline")
        after = trials(peak, reps, case=case, kind="peak")
        error = select(accuracy, case=case, k=config["parameters"]["snap-time-interval"])
        rows.append((case, measured(hist, "histogram_seconds"), overhead(base, hist, "simulation_seconds"),
                     overhead(before, after, "total_seconds"), med(error, "normalized_rmse", 100)))
        maps.append((case, med(after, "field_bytes", 1e-6), med(after, "update_seconds"), med(after, "host_copy_seconds"),
                     med(after, "write_including_mesh_seconds")))
    table("Traitements avancés", ("Cas", "Histogramme CPU (s)", "Surcoût histogramme (%)", "Surcoût carte max (%)", "RMSE carte échantillonnée (%)"), rows, "tp2_histogram/runs.csv et tp3_peak_pressure/{runs,precision}.csv")
    print("\nL'histogramme est comparé aux statistiques in-situ sans histogramme. La carte maximale est comparée à une simulation sans sortie.")
    table("Coût de la carte maximale", ("Cas", "Champ (Mo)", "Mise à jour (s)", "Copie vers hôte (s)", "Écriture avec maillage (s)"), maps, "tp3_peak_pressure/runs.csv")
    validation = read_csv(root, "tp2_histogram", "validation.csv")
    table("Validation des histogrammes", ("Cas", "TV maximale"),
          [(case, max(numbers(select(validation, case=case), "total_variation"))) for case in CASES],
          "tp2_histogram/validation.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=PROJECT_ROOT / "benchmarks/results",
                        help="Répertoire contenant les 14 campagnes")
    args = parser.parse_args()
    try:
        config = read_json(args.results, "tp1", "config.json")
        print("# Tableaux du rapport\n")
        print(f"Répertoire des mesures : `{args.results}`.")
        print("Médianes et intervalles [min, max] des essais, sauf mention contraire. "
              "Les unités Ko, Mo, Go et To utilisent les puissances de 1000. Les gains sont calculés avant agrégation.")
        protocol_tables(args.results, config)
        reference_tables(args.results, config)
        comparison_tables(args.results, config)
        scalability_tables(args.results, config)
        slice_tables(args.results, config)
        compression_tables(args.results, config)
        advanced_tables(args.results, config)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
