"""Benchmark TP1 simulation and offline pressure statistics."""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter

from common import (CASES, checkpoint_csv, check_storage, finish_campaign, finish_trial, get_sizes,
                    load_config, probe, run_command, start_campaign, summarize)
from estimate_storage import raw_run_bytes, sample_count


METRICS = {
    "total_seconds": ("simulation", "total_seconds"),
    "initialization_seconds": ("simulation", "initialization_seconds"),
    "compute_seconds": ("simulation", "compute_seconds"),
    "snapshot_write_seconds": ("simulation", "snapshot_write_seconds"),
    "sismogram_write_seconds": ("simulation", "sismogram_write_seconds"),
    "snapshot_fsync_seconds": ("simulation", "snapshot_fsync_seconds"),
    "sismogram_fsync_seconds": ("simulation", "sismogram_fsync_seconds"),
    "snapshot_mb": ("simulation", "snapshot_mb"),
    "sismogram_mb": ("simulation", "sismogram_mb"),
    "statistics_write_seconds": ("ad_hoc", "statistics", "output_file", "write_seconds"),
    "statistics_fsync_seconds": ("ad_hoc", "statistics", "output_file", "fsync_seconds"),
    "statistics_mb": ("ad_hoc", "statistics", "output_file", "size_mb"),
    **{
        f"{kind}_{phase}_seconds": ("ad_hoc", "statistics", report_kind, f"{phase}_seconds")
        for kind, report_kind in (("snapshots", "snapshots"), ("sismos", "sismograms"))
        for phase in ("read", "analysis")
    },
}


def check_volumes(directory, sim, expected_nodes):
    """Validate the TP1 binary files in bytes, outside the timed workflow."""
    for key in ("node_count", "snapshot_count", "snapshot_interval", "sample_count", "receiver_count"):
        if type(sim.get(key)) is not int or sim[key] <= 0:
            raise ValueError(f"{key} absent ou invalide dans {directory} (recompiler semproxy)")
    nodes = sim["node_count"]
    steps = range(0, sim["sample_count"], sim["snapshot_interval"])
    folder = directory / "snapshots"
    if nodes != expected_nodes or sim["snapshot_count"] != len(steps):
        raise ValueError(f"Nombre de nœuds ou de snapshots incohérent dans {directory}")
    if {p.name for p in folder.glob("snapshot_*.bin")} != {f"snapshot_{i}.bin" for i in steps}:
        raise ValueError(f"Indices de snapshots incorrects dans {folder}")
    if (folder / "mesh.bin").stat().st_size != 12 * nodes:
        raise ValueError(f"Taille du maillage incorrecte dans {folder}")
    for step in steps:
        snapshot = folder / f"snapshot_{step}.bin"
        if snapshot.stat().st_size != 4 * nodes:
            raise ValueError(f"Taille du snapshot incorrecte dans {snapshot}")

    snapshot_bytes = nodes * (12 + 4 * len(steps))
    sismogram_bytes = 8 + 4 * sim["sample_count"] * (sim["receiver_count"] + 1)
    if (directory / "sismos.bin").stat().st_size != sismogram_bytes:
        raise ValueError(f"Taille des sismogrammes incorrecte dans {directory}")
    if (round(sim["snapshot_mb"] * 1e6) != snapshot_bytes or
            round(sim["sismogram_mb"] * 1e6) != sismogram_bytes):
        raise ValueError(f"Volumes de metrics.json incohérents dans {directory}")
    return snapshot_bytes, sismogram_bytes


def read_metrics(path, workflow_seconds, expected_nodes, params):
    report = json.loads(path.read_text(encoding="utf-8"))
    values = {}
    for name, parts in METRICS.items():
        value = report
        for part in parts:
            value = value[part]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Mesure absente ou invalide : {name} dans {path}")
        values[name] = value
    if not math.isfinite(workflow_seconds) or workflow_seconds <= 0:
        raise ValueError(f"Durée du workflow invalide dans {path}")
    for name in ("compute_seconds", "snapshot_write_seconds", "snapshots_read_seconds"):
        if values[name] <= 0:
            raise ValueError(f"Durée nulle pour {name} dans {path}")
    sim = report["simulation"]
    if (sim["fsync_outputs"] is not True or sim["outputs"] != "both" or report["in_situ"] is not None
            or sim["sample_count"] != sample_count(params)
            or sim["snapshot_interval"] != params["snap-time-interval"]):
        raise ValueError(f"Protocole TP1 inattendu dans {path}")
    snapshot_bytes, sismogram_bytes = check_volumes(path.parent, sim, expected_nodes)
    stats_path = path.with_name("statistics_ad-hoc.json")
    if stats_path.stat().st_size != round(values["statistics_mb"] * 1e6):
        raise ValueError(f"Taille des statistiques incohérente dans {path.parent}")
    # Binary I/O includes the mesh exactly once. Statistics JSON is timed separately.
    values["snapshot_persistence_seconds"] = values["snapshot_write_seconds"] + values["snapshot_fsync_seconds"]
    values["sismogram_persistence_seconds"] = values["sismogram_write_seconds"] + values["sismogram_fsync_seconds"]
    values["statistics_persistence_seconds"] = values["statistics_write_seconds"] + values["statistics_fsync_seconds"]
    io_seconds = sum(values[name] for name in (
        "snapshot_persistence_seconds", "sismogram_persistence_seconds",
        "snapshots_read_seconds", "sismos_read_seconds",
    ))
    workflow = {
        "workflow_seconds": workflow_seconds,
        "statistics_analysis_seconds": values["snapshots_analysis_seconds"] + values["sismos_analysis_seconds"],
        "io_seconds": io_seconds,
        "io_compute_ratio": io_seconds / values["compute_seconds"],
        "io_share_percent": 100 * io_seconds / workflow_seconds,
        "total_mb": values["snapshot_mb"] + values["sismogram_mb"],
        "theoretical_snapshot_mb": snapshot_bytes / 1e6,
        "theoretical_sismogram_mb": sismogram_bytes / 1e6,
        # Effective application throughput in decimal GB/s, including buffering.
        "snapshot_write_gbps": values["snapshot_mb"] / 1000 / values["snapshot_write_seconds"],
        "snapshot_read_gbps": values["snapshot_mb"] / 1000 / values["snapshots_read_seconds"],
    }
    report["ad_hoc"]["workflow"] = workflow
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    values.update(workflow)
    return values


def save_results(records, output):
    checkpoint_csv(output / "runs.csv", records)
    groups = {}
    for row in records:
        groups.setdefault(row["elements"], []).append(row)
    summary = []
    units = {"mb": "MB", "seconds": "s", "ratio": "ratio", "percent": "%", "gbps": "GB/s"}
    for size, trials in groups.items():
        first = trials[0]
        for metric in first:
            if metric in ("size", "elements", "nodes", "repeat"):
                continue
            summary.append({"size": first["size"], "elements": size, "nodes": first["nodes"],
                            "metric": metric, **summarize(t[metric] for t in trials),
                            "unit": units[metric.rsplit("_", 1)[-1]]})
    checkpoint_csv(output / "summary.csv", summary)
    return summary


def write_extrapolation(config, output):
    params = config["parameters"]
    nodes = 19_000_000_000
    samples = sample_count(params)
    snapshots = len(range(0, samples, params["snap-time-interval"]))
    checkpoint_csv(output / "volume_extrapolation.csv", [{
        "nodes": nodes, "samples": samples,
        "snapshot_interval_steps": params["snap-time-interval"], "snapshots": snapshots,
        "one_field_gb": 4 * nodes / 1e9, "mesh_gb": 12 * nodes / 1e9,
        "fields_gb": 4 * nodes * snapshots / 1e9,
        "fields_with_mesh_gb": nodes * (12 + 4 * snapshots) / 1e9,
    }])


def plot_summary(summary, output, plt):
    from matplotlib.ticker import LogFormatterSciNotation, LogLocator, NullFormatter

    nodes = sorted({row["nodes"] for row in summary})
    colors = {"write": "#2878b5", "read": "#008371", "analysis": "#d66a14"}

    def series(metric):
        return sorted((row for row in summary if row["metric"] == metric), key=lambda row: row["nodes"])

    def draw(ax, metric, label, color=None):
        rows = series(metric)
        line, = ax.plot(nodes, [r["median"] for r in rows], "o-", label=label, color=color, markersize=4)
        ax.fill_between(nodes, [r["min"] for r in rows], [r["max"] for r in rows],
                        color=line.get_color(), alpha=.16, linewidth=0)

    def format_axis(ax, title, ylabel, log_y=False):
        ax.set(title=title, xlabel="Nombre de nœuds", ylabel=ylabel, xscale="log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=8))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_formatter(LogFormatterSciNotation(minor_thresholds=(math.inf, math.inf)))
        if log_y:
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.25)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize="small", frameon=False)

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(output / filename)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for metric, label in (("workflow_seconds", "Workflow complet"), ("compute_seconds", "Calcul du solveur"),
                          ("initialization_seconds", "Initialisation"),
                          ("statistics_analysis_seconds", "Calcul des statistiques"),
                          ("statistics_persistence_seconds", "JSON (écriture + fsync)")):
        draw(axes[0], metric, label)
    format_axis(axes[0], "Durées globales", "Temps (s)", log_y=True)
    for ax, title, write, read in (
        (axes[1], "Snapshots", "snapshot", "snapshots"),
        (axes[2], "Sismogrammes", "sismogram", "sismos"),
    ):
        draw(ax, f"{write}_persistence_seconds", "Écriture + fsync", colors["write"])
        draw(ax, f"{read}_read_seconds", "Relecture immédiate", colors["read"])
        draw(ax, f"{read}_analysis_seconds", "Analyse", colors["analysis"])
        format_axis(ax, title, "Temps (s)", log_y=True)
    fig.suptitle("Workflow ad-hoc (médiane et min–max)")
    save(fig, "workflow_times.svg")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    draw(ax, "io_share_percent", "Médiane et min–max")
    ax.set_ylim(bottom=0, top=min(100, ax.get_ylim()[1]))
    format_axis(ax, "Part des E/S binaires dans le workflow ad-hoc", "Part du temps total (%)")
    save(fig, "io_share.svg")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, prefix, title in zip(axes, ("snapshot", "sismogram"), ("Snapshots", "Sismogrammes")):
        draw(ax, f"{prefix}_write_seconds", "Écriture", colors["write"])
        draw(ax, f"{prefix}_persistence_seconds", "Écriture + fsync", colors["analysis"])
        format_axis(ax, title, "Temps (s)", log_y=True)
    fig.suptitle("Coût de la persistance (médiane et min–max)")
    save(fig, "write_persistence.svg")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, label, color in (("snapshot", "Snapshots avec maillage", "#2878b5"),
                              ("sismogram", "Sismogrammes", "#d66a14")):
        ax.plot(nodes, [r["median"] for r in series(f"{key}_mb")], "o-", color=color,
                markersize=4, label=label)
    format_axis(ax, "Volumes binaires par essai", "Volume (MB)", log_y=True)
    save(fig, "volume_model.svg")


def save_examples(directory, figures, steps, dt):
    """Render the first S/M/L trial outside the timed workflow."""
    scripts = Path(__file__).resolve().parents[1] / "visualisation"
    visualizer = str(scripts / "visualize.py")
    sismos = figures / f"sismos_{directory.name}.svg"
    run_command([sys.executable, visualizer, "sismos", "sismos.bin", "--output", str(sismos)],
                directory, "sismos")
    if len(steps) < 3:
        # The visualizer only renders the one or two available fields here.
        run_command([sys.executable, visualizer, "snapshots", "snapshots", "--out-dir", "figures"],
                    directory, "snapshots")
        for step in steps:
            shutil.copyfile(directory / "figures" / f"snapshot_{step}.svg",
                            figures / f"snapshot_{step}_{directory.name}.svg")
        # finish_trial verifies and removes the local renders including sismos.svg.
        shutil.copyfile(sismos, directory / "sismos.svg")
        return steps
    # The default 5 Hz source peaks at 0.2 s. Show the outgoing wave afterwards.
    selected = [min(steps, key=lambda i: abs((i + 1) * dt - t)) for t in (0.4, 0.6, 0.8)]
    if len(set(selected)) < 3:
        selected = [steps[0], steps[len(steps) // 2], steps[-1]]
    target = figures / f"propagation_{directory.name}.svg"
    run_command([sys.executable, str(scripts / "visualize_propagation.py"), "snapshots",
                 "--steps", *map(str, selected), "--dt", str(dt), "--output", str(target)],
                directory, "propagation")
    if not target.stat().st_size or not sismos.stat().st_size:
        raise ValueError(f"Figure de visualisation vide pour {directory.name}")
    return ()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        config_path = args.config.resolve()
        config = load_config(config_path)
        # Vérifier la dépendance existante avant de lancer une simulation coûteuse.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sizes = get_sizes(config)
        params = config["parameters"]
        interval = config["parameters"]["snap-time-interval"]
        if config["repetitions"] < 5:
            raise ValueError("Le benchmark TP1 demande au moins cinq répétitions par taille")
        help_text = probe(config["executable"], "--help") or ""
        if "--fsync-outputs" not in help_text:
            raise ValueError("Recompiler semproxy pour disposer de --fsync-outputs")
        peak = raw_run_bytes(config, sizes[-1][1], "both", interval, extra_step=True)
        output, work = start_campaign("tp1-ad-hoc", config, peak)
        environment_path = output / "environment.json"
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        environment.update(tp1_protocol="offline_statistics",
                           filesystem_df=probe("df", "-T", str(work)),
                           cache_policy="Écritures synchronisées (fsync). Relecture immédiate sans purge du cache.",
                           timing="Temps mural de la simulation et de l'analyse Python. Figures hors chronométrage.")
        environment_path.write_text(json.dumps(environment, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
        analyzer = str(Path(__file__).resolve().parents[1] / "analyze.py")
        records = []
        for case, size in sizes:
            required = raw_run_bytes(config, size, "both", interval, extra_step=True)
            for repeat in range(1, config["repetitions"] + 1):
                check_storage(config, required)
                directory = work / f"{case}-n{size}-run{repeat:02d}"
                directory.mkdir()
                print(f"{case} : essai {repeat}/{config['repetitions']} — {directory}", flush=True)
                command = [config["executable"], "--ex", str(size), "--ey", str(size),
                           "--ez", str(size), "--mesh", "cartesian",
                           "--method", "sem", "--implem", "makutu", "--mode", "ad-hoc",
                           "--outputs", "both", "--fsync-outputs"]
                for name, value in params.items():
                    command.extend([f"--{name}", str(value)])
                command.extend(["--recepteur", str(output / "receivers.txt"),
                                "--is-snapshots", "--snap-folder", "snapshots"])
                start = perf_counter()
                run_command(command, directory, "simulation")
                run_command([sys.executable, analyzer, "--snapshots", "snapshots",
                             "--dt", str(params["dt"]), "--sismos", "sismos.bin", "--fsync-outputs"],
                            directory, "analysis")
                elapsed = perf_counter() - start
                nodes = (size * params["order"] + 1) ** 3
                values = read_metrics(directory / "metrics.json", elapsed, nodes, params)
                render_steps = ()
                if case in CASES and repeat == 1:
                    steps = range(0, sample_count(params), interval)
                    render_steps = save_examples(directory, output / "figures", steps, params["dt"])
                records.append({"size": case, "elements": size, "nodes": nodes, "repeat": repeat, **values})
                summary = save_results(records, output)
                finish_trial(directory, output, render_steps=render_steps)
        plot_summary(summary, output / "figures", plt)
        write_extrapolation(config, output)
        finish_campaign(output, work, len(sizes) * config["repetitions"])
        print(f"Résultats, synthèse et figures : {output}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
