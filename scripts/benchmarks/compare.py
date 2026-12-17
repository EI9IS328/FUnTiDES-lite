"""Run and compare real ad-hoc and in-situ TP2 measurements."""

import argparse
import json
import math
from pathlib import Path
import subprocess
from statistics import fmean
import sys
from time import perf_counter

from common import (CASES, checkpoint_csv, check_storage, finish_campaign, finish_trial, get_sizes,
                    load_config, probe, run_command, start_campaign, summarize, write_csv)
from estimate_storage import count_receivers, estimate, raw_run_bytes, sample_count


FIELDS = (
    "minimum_pressure", "maximum_pressure", "maximum_absolute_pressure",
    "mean_pressure", "pressure_variance",
)
MODE_COLORS = {"ad-hoc": "#2878b5", "in-situ": "#d66a14"}
STYLES = {"ad-hoc": "-", "in-situ": "--"}
MARKERS = {"ad-hoc": "o", "in-situ": "^"}


def number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Valeur absente ou invalide : {label}")
    return float(value)


def nested(report, *keys):
    value = report
    for key in keys:
        value = value[key]
    return number(value, ".".join(keys))


def read_run(directory, kind, mode, wall_seconds, size, config, interval, *, fsync=False):
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    sim = report["simulation"]
    if sim.get("outputs") != kind:
        raise ValueError("Recompiler semproxy : outputs dans metrics.json doit correspondre au workflow")
    insitu = mode == "in-situ"
    if (report["in_situ"] is not None) != insitu:
        raise ValueError("Mode incorrect dans metrics.json")
    filename = "statistics_in-situ.json" if insitu else "statistics_ad-hoc.json"
    stats = json.loads((directory / filename).read_text(encoding="utf-8"))
    other = "sismograms" if kind == "snapshots" else "snapshots"
    if stats.get(other) is not None or not stats.get(kind):
        raise ValueError("Les sorties ne sont pas isolées")
    samples = sim["sample_count"]
    if type(samples) is not int or samples <= 0:
        raise ValueError("Nombre de pas physiques invalide")
    rows = stats[kind]["per_snapshot" if kind == "snapshots" else "per_receiver"]
    if not rows:
        raise ValueError("Statistiques vides")
    if kind == "snapshots":
        if [r["timestep_index"] for r in rows] != list(range(0, samples, interval)):
            raise ValueError("Pas analysés incorrects")
        # An integer keeps the existing cubic cases; a triplet supports weak scaling.
        dimensions = (size, size, size) if isinstance(size, int) else size
        nodes = math.prod(n * config["parameters"]["order"] + 1 for n in dimensions)
        if any(r["node_count"] != nodes or not math.isfinite(r["time_seconds"]) for r in rows):
            raise ValueError("Métadonnées de snapshots incorrectes")
    elif any(r["receiver_index"] != i or r["sample_count"] != samples
             for i, r in enumerate(rows)):
        raise ValueError("Métadonnées des récepteurs incorrectes")
    if any(not math.isfinite(r[key]) for r in rows for key in FIELDS):
        raise ValueError("Statistiques non finies")
    prefix = "snapshot" if kind == "snapshots" else "sismogram"
    raw_mb = nested(report, "simulation", prefix + "_mb")
    raw_write = nested(report, "simulation", prefix + "_write_seconds")
    if nested(report, "simulation", ("sismogram" if kind == "snapshots" else "snapshot") + "_mb") != 0:
        raise ValueError("Données brutes de l'autre workflow présentes")
    measurements = {
        "workflow_seconds": number(wall_seconds, "workflow_seconds"),
        "simulation_seconds": nested(report, "simulation", "total_seconds"),
        "compute_seconds": nested(report, "simulation", "compute_seconds"),
        "write_raw_seconds": raw_write,
        "raw_mb": raw_mb,
    }
    timing = report["in_situ"] if insitu else report["ad_hoc"]["statistics"]
    if insitu:
        if raw_mb != 0 or raw_write != 0 or (directory / "sismos.bin").exists() or (directory / "snapshots").exists():
            raise ValueError("Données brutes présentes en in-situ")
        measurements["read_seconds"] = 0.0
    else:
        measurements["read_seconds"] = number(timing[kind]["read_seconds"], "read_seconds")
    measurements["analysis_seconds"] = number(timing[kind]["analysis_seconds"], "analysis_seconds")
    measurements["write_statistics_seconds"] = number(timing["output_file"]["write_seconds"], "write_statistics_seconds")
    measurements["statistics_mb"] = number(timing["output_file"]["size_mb"], "statistics_mb")
    if round(measurements["statistics_mb"] * 1e6) != (directory / filename).stat().st_size:
        raise ValueError("Taille du JSON incohérente")
    measurements["write_seconds"] = raw_write + measurements["write_statistics_seconds"]
    measurements["total_mb"] = raw_mb + measurements["statistics_mb"]
    if fsync:
        if sim.get("fsync_outputs") is not True:
            raise ValueError(f"Synchronisation des sorties manquante dans {directory}")
        if samples != sample_count(config["parameters"]):
            raise ValueError(f"Nombre de pas différent de la configuration dans {directory}")
        if kind == "sismograms" and len(rows) != count_receivers(Path(config["receivers"])):
            raise ValueError(f"Nombre de récepteurs incorrect dans {directory}")
        raw_sync = 0.0 if insitu else nested(report, "simulation", prefix + "_fsync_seconds")
        statistics_sync = number(timing["output_file"]["fsync_seconds"], "fsync_seconds")
        measurements.update(
            raw_fsync_seconds=raw_sync,
            statistics_fsync_seconds=statistics_sync,
            raw_persistence_seconds=raw_write + raw_sync,
            statistics_persistence_seconds=measurements["write_statistics_seconds"] + statistics_sync,
            write_persistence_seconds=measurements["write_seconds"] + raw_sync + statistics_sync,
        )
    return measurements, stats, samples


def compare_statistics(a, b, kind, case, size, repeat):
    key = "per_snapshot" if kind == "snapshots" else "per_receiver"
    left, right = a[kind][key], b[kind][key]
    if len(left) != len(right):
        raise ValueError("Nombre de résultats différent")
    result = []
    metadata = ("timestep_index", "node_count") if kind == "snapshots" else ("receiver_index", "sample_count")
    for index, (x, y) in enumerate(zip(left, right)):
        if any(x[name] != y[name] for name in metadata):
            raise ValueError("Instants ou dimensions incompatibles")
        for name in FIELDS:
            va, vb = x[name], y[name]
            if not all(map(math.isfinite, (va, vb))):
                raise ValueError("Résultat non fini")
            result.append({"data": kind, "case": case, "elements": size,
                           "repeat": repeat, "index": index, "statistic": name,
                           "ad_hoc": va, "in_situ": vb, "absolute_error": abs(va-vb)})
    return result


def precision_row(dense, case, size, interval, samples):
    """Isolate sampling error on one trajectory, starting at solver index zero."""
    full = dense["snapshots"]["per_snapshot"]
    if not full or [r["timestep_index"] for r in full] != list(range(samples)):
        raise ValueError("Référence temporelle incompatible")
    rows = full[::interval]
    reference_peak = max(r["maximum_absolute_pressure"] for r in full)
    peak = max(r["maximum_absolute_pressure"] for r in rows)
    reference_mean = fmean(r["mean_pressure"] for r in full)
    mean = fmean(r["mean_pressure"] for r in rows)
    return {"case": case, "elements": size, "interval_steps": interval,
            "source": "in-situ" if interval == 1 else "subsampled-in-situ",
            "analyzed_snapshots": len(rows), "reference_snapshots": len(full),
            "maximum_absolute_pressure": peak,
            "reference_maximum_absolute_pressure": reference_peak,
            "peak_loss_percent": 100 * (reference_peak - peak) / reference_peak if reference_peak else None,
            "temporal_mean_pressure": mean,
            "reference_temporal_mean_pressure": reference_mean,
            "temporal_mean_absolute_error": abs(mean - reference_mean)}


def sampling_validation_row(reference, ad_hoc, repeat, samples):
    """Compare one real trial with the full and subsampled in-situ trajectory."""
    rows = ad_hoc["snapshots"]["per_snapshot"]
    k = reference["interval_steps"]
    if samples != reference["reference_snapshots"] or (
            [r["timestep_index"] for r in rows] != list(range(0, samples, k))):
        raise ValueError(f"Instants ad-hoc incompatibles avec la référence pour l'essai {repeat}")
    result = {"case": reference["case"], "elements": reference["elements"], "repeat": repeat,
              "interval_steps": k, "reference_snapshots": samples, "analyzed_snapshots": len(rows)}
    for metric, measured in (
        ("maximum_absolute_pressure", max(r["maximum_absolute_pressure"] for r in rows)),
        ("temporal_mean_pressure", fmean(r["mean_pressure"] for r in rows)),
    ):
        full = reference[f"reference_{metric}"]
        sampled = reference[metric]
        result[f"full_{metric}"] = full
        result[f"subsampled_{metric}"] = sampled
        result[f"ad_hoc_{metric}"] = measured
        result[f"abs_diff_full_subsampled_{metric}"] = abs(full - sampled)
        result[f"abs_diff_subsampled_ad_hoc_{metric}"] = abs(sampled - measured)
        result[f"abs_diff_full_ad_hoc_{metric}"] = abs(full - measured)
    return result


def paired_workflow(records):
    pairs = {}
    for record in records:
        key = (record["data"], record["case"], record["elements"])
        mode = record["mode"]
        pair = pairs.setdefault(key, {}).setdefault(record["repeat"], {})
        elapsed = number(record["measurements"]["workflow_seconds"], "workflow_seconds")
        if not elapsed or mode in pair:
            raise ValueError(f"Durée nulle ou essai en double pour {key}, {mode}")
        pair[mode] = elapsed
    result = []
    for (kind, case, size), trials in pairs.items():
        for repeat, pair in trials.items():
            if pair.keys() != {"ad-hoc", "in-situ"}:
                raise ValueError(f"Paire ad-hoc / in-situ incomplète pour {kind}, N={size}, essai {repeat}")
            ad, insitu = pair["ad-hoc"], pair["in-situ"]
            result.append({"data": kind, "case": case, "elements": size, "repeat": repeat,
                           "ad_hoc_seconds": ad, "in_situ_seconds": insitu,
                           "gain_percent": 100 * (ad - insitu) / ad})
    return result


def comparison_summary(records, paired):
    groups = {}
    for row in records:
        key = row["data"], row["case"], row["elements"], row["mode"]
        groups.setdefault(key, []).append(row)
    summary = [{"data": kind, "case": case, "elements": size, "mode": mode,
                "metric": metric, "unit": "MB" if metric.endswith("_mb") else "s",
                **summarize(row["measurements"][metric] for row in group)}
               for (kind, case, size, mode), group in sorted(groups.items())
               for metric in group[0]["measurements"]]
    gains = {}
    for row in paired:
        key = row["data"], row["case"], row["elements"]
        gains.setdefault(key, []).append(row["gain_percent"])
    for (kind, case, size), values in sorted(gains.items()):
        summary.append({"data": kind, "case": case, "elements": size, "mode": "paired",
                        "metric": "gain_percent", "unit": "%", **summarize(values)})
    return summary


def plot_results(summary, output, config, plt):
    titles = {"snapshots": "Snapshots", "sismograms": "Sismogrammes"}
    kinds = [kind for kind in titles if any(r["data"] == kind for r in summary)]
    k = config["parameters"]["snap-time-interval"]
    operations = (
        ("read_seconds", "Lecture brute", "#178566"),
        ("raw_persistence_seconds", "Écriture brute + fsync", "#2878b5"),
        ("analysis_seconds", "Calcul des statistiques", "#d66a14"),
        ("statistics_persistence_seconds", "JSON + fsync", "#8554aa"),
    )
    sizes = sorted({r["elements"] for r in summary})
    groups = {(r["data"], r["mode"], r["metric"], r["elements"]): r for r in summary}

    def values(kind, mode, metric, key="median"):
        return [groups[kind, mode, metric, size][key] for size in sizes]

    def plot_band(ax, kind, mode, metric, label, color, *, log=False, marker=None):
        center = values(kind, mode, metric)
        if log and not any(center):
            return
        lower = values(kind, mode, metric, "min")
        upper = values(kind, mode, metric, "max")
        if log:
            center, lower, upper = ([v if v > 0 else math.nan for v in column]
                                    for column in (center, lower, upper))
        ax.plot(sizes, center, color=color, linestyle=STYLES.get(mode, "-"),
                marker=marker or MARKERS[mode], label=label, linewidth=1.8)
        ax.fill_between(sizes, lower, upper, color=color, alpha=.12, linewidth=0)

    def format_axis(ax, title, ylabel, *, bars=False):
        ax.set(title=title, xlabel="Éléments par direction N", ylabel=ylabel)
        ax.set_xticks(range(len(sizes)) if bars else sizes, sizes)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)

    def save(fig, name):
        fig.savefig(output / f"{name}.svg")
        plt.close(fig)

    for kind in kinds:
        cadence = f"k = {k}" if kind == "snapshots" else "chaque pas"
        title = f"{titles[kind]} · {cadence}"
        fig, ax = plt.subplots(figsize=(10.5, 4.8), layout="constrained")
        for mode in STYLES:
            for metric, label, color in operations:
                plot_band(ax, kind, mode, metric, f"{label} · {mode}", color, log=True)
        ax.set_yscale("log")
        format_axis(ax, f"Coûts par simulation · {title}", "Temps (s)")
        ax.legend(loc="center left", bbox_to_anchor=(1, .5), handlelength=3,
                  fontsize=9, frameon=False)
        save(fig, f"costs_{kind}")

        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for mode, color in MODE_COLORS.items():
            plot_band(ax, kind, mode, "workflow_seconds", mode, color)
        format_axis(ax, f"Workflow complet · {title}", "Temps (s)")
        ax.set_ylim(bottom=0)
        ax.legend(handlelength=3.5, frameon=False)
        save(fig, f"total_{kind}")

    fig, axes = plt.subplots(1, len(kinds), figsize=(5.4 * len(kinds), 4.2),
                             squeeze=False, layout="constrained")
    for ax, kind in zip(axes[0], kinds):
        ax.axhline(0, color="0.4", linestyle=":", label="Durées égales")
        plot_band(ax, kind, "paired", "gain_percent", "Médiane et min–max", "#2878b5", marker="o")
        format_axis(ax, titles[kind], "Gain de temps en in-situ (%)")
        ax.legend(frameon=False)
    save(fig, "workflow_gain")

    fig, axes = plt.subplots(len(kinds), 2, figsize=(11, 3.5 * len(kinds)),
                             squeeze=False, layout="constrained")
    for row, kind in enumerate(kinds):
        for ax, metric, label in zip(axes[row], ("write_persistence_seconds", "total_mb"),
                                     ("Écriture + fsync (s)", "Volume (MB)")):
            minima, maxima = [], []
            for mode, offset in (("ad-hoc", -.19), ("in-situ", .19)):
                center = values(kind, mode, metric)
                lower = values(kind, mode, metric, "min")
                upper = values(kind, mode, metric, "max")
                ax.bar([i + offset for i in range(len(sizes))], center, width=.38,
                       label=mode, color=MODE_COLORS[mode],
                       yerr=[[v - lo for v, lo in zip(center, lower)],
                             [hi - v for v, hi in zip(center, upper)]],
                       error_kw={"elinewidth": .8, "capsize": 2})
                minima.extend(lower)
                maxima.extend(upper)
            if min(minima) > 0 and max(maxima) >= 100 * min(minima):
                ax.set_yscale("log")
                ax.set_ylim(bottom=min(minima) / 2)
            format_axis(ax, titles[kind], label, bars=True)
            ax.legend(frameon=False)
    fig.suptitle("Écritures par simulation · données brutes et statistiques")
    save(fig, "writes")


def plot_peak(dense, sparse, size, k, output, plt):
    fig,ax=plt.subplots(figsize=(11,5))
    rows=dense["snapshots"]["per_snapshot"]
    ax.plot([r["time_seconds"] for r in rows],[r["maximum_absolute_pressure"] for r in rows],
            linestyle="--",label="In-situ : chaque pas")
    rows=sparse["snapshots"]["per_snapshot"]
    ax.plot([r["time_seconds"] for r in rows],[r["maximum_absolute_pressure"] for r in rows],
            linestyle="None",marker="o",label=f"Ad-hoc : un snapshot tous les {k} pas")
    ax.set(xlabel="Temps physique (s)",ylabel="Maximum spatial de |pression|",title=f"Évolution du pic — N={size}")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(output/f"peak_evolution_n{size}.svg"); plt.close(fig)


def plot_precision(precision, output, plt):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    intervals = sorted({row["interval_steps"] for row in precision})
    for ax, metric, label in zip(axes, ("peak_loss_percent", "temporal_mean_absolute_error"),
                                 ("Perte du maximum de |p| (%)",
                                  "Écart absolu de la moyenne temporelle (unités de pression)")):
        for case, marker in zip(CASES, ("o", "s", "^")):
            rows = sorted((r for r in precision if r["case"] == case), key=lambda r: r["interval_steps"])
            if not rows:
                continue
            name = f"{case} (N = {rows[0]['elements']})"
            if rows[0][metric] is None:
                name += " — pic de référence nul, perte indéfinie"
            ax.plot([r["interval_steps"] for r in rows], [r[metric] for r in rows],
                    marker=marker, label=name)
        ax.set(xlabel="Intervalle k (pas de temps)", ylabel=label, xticks=intervals)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("Sous-échantillonnage des statistiques in-situ · indices 0, k, 2k…")
    fig.savefig(output / "temporal_precision.svg")
    plt.close(fig)


def save_results(output, records, validation, precision):
    pairs = paired_workflow(records)
    summary = comparison_summary(records, pairs)
    checkpoint_csv(output / "runs.csv", [
        {k: v for k, v in row.items() if k != "measurements"} | row["measurements"] for row in records
    ])
    checkpoint_csv(output / "workflow_pairs.csv", pairs)
    checkpoint_csv(output / "summary.csv", summary)
    checkpoint_csv(output / "validation.csv", validation)
    if precision:
        checkpoint_csv(output / "precision.csv", precision)
    return summary


def command(config,size,kind,mode,interval,receivers):
    ex,ey,ez = (size,size,size) if isinstance(size,int) else size
    result=[config["executable"],"--outputs",kind,"--mode",mode,"--ex",str(ex),"--ey",str(ey),"--ez",str(ez),
            "--mesh","cartesian","--method","sem","--implem","makutu"]
    for key,value in config["parameters"].items():
        result.extend([f"--{key}",str(interval if key=="snap-time-interval" else value)])
    if kind=="sismograms":
        result.extend(["--recepteur",str(receivers)])
    elif mode=="ad-hoc":
        result.extend(["--is-snapshots","--snap-folder","snapshots"])
    return result


def execute(config,size,kind,mode,interval,directory,receivers,analyzer):
    required = raw_run_bytes(config, size, kind, interval, extra_step=True) if mode == "ad-hoc" else 0
    check_storage(config, required)
    directory.mkdir()
    start=perf_counter()
    simulation = command(config,size,kind,mode,interval,receivers)
    run_command([*simulation, "--fsync-outputs"], directory, "simulation")
    if mode=="ad-hoc":
        args=[sys.executable,str(analyzer)]
        args.extend(["--snapshots","snapshots","--dt",str(config["parameters"]["dt"])] if kind=="snapshots" else ["--sismos","sismos.bin"])
        run_command([*args, "--fsync-outputs"], directory, "analysis")
    elapsed=perf_counter()-start
    return read_run(directory,kind,mode,elapsed,size,config,interval,fsync=True)


def run_extrema_case(config, size, backend, directory):
    interval = config["parameters"]["snap-time-interval"]
    check_storage(config, 0)
    directory.mkdir()
    cmd = command(config, size, "snapshots", "in-situ", interval, None)
    cmd.extend(("--extrema-backend", backend))
    start = perf_counter()
    run_command(cmd, directory, "simulation")
    wall = perf_counter() - start
    _, stats, samples = read_run(directory, "snapshots", "in-situ", wall,
                                 size, config, interval)
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    measured = report["extrema_comparison"]
    if measured["backend"] != backend or "cuda" not in measured["execution_space"].lower():
        raise ValueError("La comparaison CPU/GPU exige une simulation CUDA dans les deux cas")
    nodes = (config["parameters"]["order"] * size + 1) ** 3
    calls = len(stats["snapshots"]["per_snapshot"])
    if measured["calls"] != calls:
        raise ValueError("Nombre de mesures des extrema incohérent")
    values = {key: number(measured[key], key) for key in (
        "prepare_seconds", "compute_seconds", "result_seconds", "total_seconds",
        "input_bytes", "result_bytes")}
    if any(type(measured[key]) is not int for key in ("input_bytes", "result_bytes", "calls")):
        raise ValueError("Compteurs d'octets/appels invalides")
    if backend == "cpu" and (measured["input_bytes"] != calls * nodes * 4 or measured["result_bytes"] != 0):
        raise ValueError("Volume de copie du champ incohérent")
    if backend == "kokkos" and (measured["input_bytes"] != 0 or measured["result_bytes"] <= 0):
        raise ValueError("Volume de récupération GPU incohérent")
    if measured["total_seconds"] < sum(measured[key] for key in ("prepare_seconds", "compute_seconds", "result_seconds")):
        raise ValueError("Chronomètres du bloc incohérents")
    values.update(workflow_seconds=wall, calls=calls, nodes=nodes, samples=samples,
                  execution_space=measured["execution_space"])
    return values, stats


def extrema_summary(records):
    groups = {}
    for row in records:
        groups.setdefault((row["case"], row["elements"], row["backend"]), []).append(row)
    return [{"case": case, "elements": size, "backend": backend,
             "metric": metric, "unit": "bytes" if metric.endswith("_bytes") else "s",
             **summarize(row[metric] for row in rows)}
            for (case, size, backend), rows in sorted(groups.items())
            for metric in ("prepare_seconds", "compute_seconds", "result_seconds",
                           "total_seconds", "input_bytes", "result_bytes", "workflow_seconds")]


def plot_extrema_comparison(summary, output, plt):
    time_label = "Temps cumulé médian (s)"
    for name, title, ylabel in (
        ("compute", "Calcul des extrema", time_label),
        ("total", "Extrema avec transferts", time_label),
        ("volume", "Copies explicites vers l’hôte", "Volume cumulé par simulation (octets)"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for backend, label, color, style, marker, volume_metric in (
            ("cpu", "CPU séquentiel", "#2878b5", "-", "o", "input_bytes"),
            ("kokkos", "GPU Kokkos/CUDA", "#d66a14", "--", "^", "result_bytes"),
        ):
            # CPU copies the field, GPU copies only the reduction result.
            # These counters exclude implicit unified-memory migrations.
            metric = volume_metric if name == "volume" else f"{name}_seconds"
            rows = sorted((r for r in summary if r["backend"] == backend and r["metric"] == metric),
                          key=lambda r: r["elements"])
            ax.plot([r["elements"] for r in rows], [r["median"] for r in rows],
                    label=label, color=color, linestyle=style, marker=marker, linewidth=2)
        ax.set(xlabel="Éléments par direction N", ylabel=ylabel, title=title)
        if name == "volume":
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.22)
        ax.legend(loc="center left" if name == "volume" else "best", frameon=False, handlelength=3)
        fig.savefig(output / f"cpu_gpu_{name}.svg")
        plt.close(fig)

    # Stack component medians. The independently timed total is in cpu_gpu_total.svg.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, backend, title, copy_metric, copy_label in (
        (axes[0], "cpu", "CPU séquentiel", "prepare_seconds", "Copie du champ vers le CPU"),
        (axes[1], "kokkos", "GPU Kokkos/CUDA", "result_seconds", "Retour du résultat et finalisation"),
    ):
        times = {(r["elements"], r["metric"]): r["median"] for r in summary if r["backend"] == backend}
        sizes = sorted({size for size, _ in times})
        compute = [times[n, "compute_seconds"] for n in sizes]
        copies = [times[n, copy_metric] for n in sizes]
        positions = range(len(sizes))
        ax.bar(positions, compute, color="#2878b5", label="Calcul des extrema")
        ax.bar(positions, copies, bottom=compute, color="#d66a14", label=copy_label)
        ax.set_xticks(positions, sizes)
        ax.set(title=title, xlabel="Éléments par direction N", ylabel="Temps cumulé médian par opération (s)")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Extrema · calcul et transferts par simulation")
    fig.savefig(output / "cpu_gpu_breakdown.svg")
    plt.close(fig)


def compare_cpu_gpu(config, cases, help_text):
    if "--extrema-backend" not in help_text:
        raise ValueError("Recompiler semproxy : --extrema-backend est absent")
    if "kokkos execution space: cuda" not in help_text.lower():
        raise ValueError("Expérience CPU/GPU : un exécutable CUDA et une machine GPU sont nécessaires")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = get_sizes(config, cases)
    output, work = start_campaign("extrema-cpu-vs-gpu", config, 0)
    figures = output / "figures"
    env = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    print(f"Comparaison des extrema : {len(selected) * 2 * config['repetitions']} simulations CUDA, aucun snapshot brut.", flush=True)
    if env["build"].get("CMAKE_BUILD_TYPE") != "Release":
        print("Compilation Release non confirmée par CMakeCache ; vérifier les options d'optimisation.", flush=True)
    records, extrema = [], []
    for case, n in selected:
        for repeat in range(1, config["repetitions"] + 1):
            pair = {}
            order = ("cpu", "kokkos") if repeat % 2 else ("kokkos", "cpu")
            for backend in order:
                directory = work / f"{case}-n{n}-run{repeat:02d}-{backend}"
                print(f"{case} N={n} essai {repeat} : extrema {backend}", flush=True)
                values, stats = run_extrema_case(config, n, backend, directory)
                records.append({"case": case, "elements": n, "repeat": repeat,
                                "backend": backend, **values})
                pair[backend] = stats["snapshots"]["per_snapshot"]
                for row in pair[backend]:
                    extrema.append({"case": case, "elements": n, "repeat": repeat,
                                    "backend": backend, "timestep_index": row["timestep_index"],
                                    "time_seconds": row["time_seconds"],
                                    **{key: row[key] for key in FIELDS[:3]}})
            if records[-1]["samples"] != records[-2]["samples"] or records[-1]["calls"] != records[-2]["calls"]:
                raise ValueError("Les deux chemins n'ont pas analysé les mêmes nombres de champs/pas")
            if [r["timestep_index"] for r in pair["cpu"]] != [r["timestep_index"] for r in pair["kokkos"]]:
                raise ValueError("Les instants analysés diffèrent")
            write_csv(output / "runs.csv", records)
            write_csv(output / "summary.csv", extrema_summary(records))
            write_csv(output / "extrema.csv", extrema)
            for backend in order:
                finish_trial(work / f"{case}-n{n}-run{repeat:02d}-{backend}", output)
    summary = extrema_summary(records)
    plot_extrema_comparison(summary, figures, plt)
    finish_campaign(output, work, len(selected) * 2 * config["repetitions"])
    print(f"Résultats CPU/GPU : {output}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("--cases",nargs="+",choices=("S","M","L"),help="Limiter aux tailles de référence")
    parser.add_argument("--data",nargs="+",choices=("snapshots","sismograms"),default=["snapshots","sismograms"])
    parser.add_argument("--compare-cpu-gpu", action="store_true",
                        help="Comparer les extrema CPU hôte / GPU avec config.json")
    args=parser.parse_args()
    try:
        config_path = args.config.resolve()
        config = load_config(config_path, None if args.compare_cpu_gpu else "compare")
        if (args.cases and len(set(args.cases))!=len(args.cases)) or len(set(args.data))!=len(args.data):
            raise ValueError("Cas ou types de données répétés")
        # Old builds accept unknown flags, so reject them before a costly run.
        help_result = subprocess.run([config["executable"], "--help"],
                                     capture_output=True, text=True, check=True)
        if "--outputs" not in help_result.stdout:
            raise ValueError("Recompiler semproxy : l'exécutable ne propose pas --outputs")
        if args.compare_cpu_gpu:
            if args.data != ["snapshots", "sismograms"]:
                raise ValueError("--data est réservé à la comparaison ad-hoc/in-situ")
            compare_cpu_gpu(config, args.cases, help_result.stdout)
            return
        if "--fsync-outputs" not in help_result.stdout:
            raise ValueError("Recompiler semproxy pour disposer de --fsync-outputs")
        if config["repetitions"] < 5:
            raise ValueError("La comparaison exige au moins cinq paires par taille et par sortie")
        import numpy  # noqa: F401 — required by analyze.py
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        selected = get_sizes(config, args.cases)
        repetitions = config["repetitions"]
        k = config["parameters"]["snap-time-interval"]
        references = sum(case in CASES for case, _ in selected)
        precision_runs = references if "snapshots" in args.data else 0
        print(f"Tailles : {selected} ; types : {args.data} ; essais : {repetitions}")
        timed_runs = len(selected) * 2 * repetitions * len(args.data)
        print(f"Simulations prévues : {timed_runs} chronométrées et {precision_runs} pour la précision")
        _, _, volumes = estimate(config_path, args.cases, args.data)
        peak = max(row["peak_bytes"] for row in volumes)
        total = sum(row["snapshots_bytes"] + row["sismograms_bytes"] for row in volumes)
        print(f"Écritures binaires prévues {total/1e9:.3f} GB, pic temporaire {peak/1e9:.3f} GB.")
        backend = next((line.partition(":")[2].strip().lower() for line in help_result.stdout.splitlines()
                        if line.startswith("Kokkos execution space:")), "vector")
        output, work = start_campaign(f"ad-hoc-vs-in-situ-{backend}", config, peak)
        environment_path = output / "environment.json"
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        environment.update(tp2_comparison_protocol="persistent_outputs",
                           filesystem_df=probe("df", "-T", str(work)),
                           cache_policy="Écritures synchronisées (fsync). Relecture immédiate sans purge du cache.",
                           timing="Temps mural du workflow, statistiques et persistance incluses. Figures hors chronométrage.")
        environment_path.write_text(json.dumps(environment, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
        receivers = output / "receivers.txt"
        analyzer=Path(__file__).resolve().parents[1]/"analyze.py"
        records=[]; validation=[]; precision=[]; peak_inputs=[]
        sampling_validation = []
        for case,n in selected:
            for kind in args.data:
                ad_hoc_trials = []
                for repeat in range(1,repetitions+1):
                    pair={}
                    modes=("ad-hoc","in-situ") if repeat%2 else ("in-situ","ad-hoc")
                    for mode in modes:
                        directory=work/f"{case}-n{n}-{kind}-run{repeat:02d}-{mode}"
                        print(f"{case} N={n} {kind} essai {repeat}/{repetitions} : {mode}",flush=True)
                        values,stats,samples=execute(config,n,kind,mode,k,directory,receivers,analyzer)
                        if kind == "snapshots" and case in CASES and mode == "ad-hoc":
                            ad_hoc_trials.append((repeat, stats, samples))
                        records.append({"data":kind,"case":case,"elements":n,"mode":mode,"repeat":repeat,"samples":samples,"measurements":values})
                        pair[mode]=stats
                    validation.extend(compare_statistics(pair["ad-hoc"],pair["in-situ"],kind,case,n,repeat))
                    save_results(output,records,validation,precision)
                    for mode in modes:
                        finish_trial(work / f"{case}-n{n}-{kind}-run{repeat:02d}-{mode}", output)
                if kind == "snapshots" and case in CASES:
                    print(f"{case} N={n} : référence in-situ à chaque pas",flush=True)
                    reference = work / f"{case}-n{n}-precision-reference"
                    _,dense,dense_samples=execute(config,n,kind,"in-situ",1,reference,receivers,analyzer)
                    peak_inputs.append((dense, ad_hoc_trials[0][1], n, k))
                    for interval in sorted(config["precision_intervals"]):
                        row = precision_row(dense, case, n, interval, dense_samples)
                        precision.append(row)
                        if interval == k:
                            for repeat, stats, samples in ad_hoc_trials:
                                sampling_validation.append(sampling_validation_row(row, stats, repeat, samples))
                    checkpoint_csv(output / "sampling_validation.csv", sampling_validation)
                    save_results(output,records,validation,precision)
                    finish_trial(reference, output)
        summary=save_results(output,records,validation,precision)
        figures = output / "figures"
        plot_results(summary,figures,config,plt)
        for dense,sparse,n,k in peak_inputs:
            plot_peak(dense,sparse,n,k,figures,plt)
        if precision:
            plot_precision(precision, figures, plt)
        finish_campaign(output, work, timed_runs)
        print(f"Campagne terminée. Tableaux : {output} ; figures : {figures}")
    except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError,ImportError,
            subprocess.SubprocessError) as error:
        parser.exit(1,f"Erreur : {error}\n")


if __name__=="__main__":
    main()
