"""Benchmark the full TP1 simulation and both visualizations."""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter

from common import (CASES, check_storage, finish_campaign, finish_trial, get_sizes,
                    load_config, run_command, start_campaign, summarize, write_csv)
from estimate_storage import raw_run_bytes


METRICS = {
    "total_seconds": ("simulation", "total_seconds"),
    "compute_seconds": ("simulation", "compute_seconds"),
    "snapshot_write_seconds": ("simulation", "snapshot_write_seconds"),
    "sismogram_write_seconds": ("simulation", "sismogram_write_seconds"),
    "snapshot_mb": ("simulation", "snapshot_mb"),
    "sismogram_mb": ("simulation", "sismogram_mb"),
    **{
        f"{kind}_{phase}_seconds": ("ad_hoc", "visualization", report_kind, f"{report_phase}_seconds")
        for kind, report_kind in (("snapshots", "snapshots"), ("sismos", "sismograms"))
        for phase, report_phase in (("read", "read"), ("analysis", "preparation"),
                                    ("visualization", "render"))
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


def read_metrics(path, workflow_seconds, expected_nodes):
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
    snapshot_bytes, sismogram_bytes = check_volumes(path.parent, report["simulation"], expected_nodes)
    # Binary data only. Mesh I/O is included once, SVG output belongs to rendering.
    io_seconds = sum(values[name] for name in (
        "snapshot_write_seconds", "sismogram_write_seconds",
        "snapshots_read_seconds", "sismos_read_seconds",
    ))
    workflow = {
        "workflow_seconds": workflow_seconds,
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
    write_csv(output / "runs.csv", records)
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
    write_csv(output / "summary.csv", summary)
    return summary


def plot_summary(summary, output, plt):
    nodes = sorted({row["nodes"] for row in summary})

    def medians(name):
        return [r["median"] for r in summary if r["metric"] == name]

    def format_axis(ax, title, ylabel, log_y=False):
        ax.set(title=title, xlabel="Nombre de nœuds", ylabel=ylabel)
        ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.25)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize="small")

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(output / filename)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for metric, label in (("workflow_seconds", "Workflow complet"),
                          ("total_seconds", "Simulation C++"), ("compute_seconds", "Calcul")):
        axes[0].plot(nodes, medians(metric), "o-", label=label)
    format_axis(axes[0], "Durées globales", "Temps médian (s)", log_y=True)
    for ax, title, write, read in (
        (axes[1], "Snapshots", "snapshot", "snapshots"),
        (axes[2], "Sismogrammes", "sismogram", "sismos"),
    ):
        for metric, label in ((f"{write}_write_seconds", "Écriture binaire"),
                              (f"{read}_read_seconds", "Lecture binaire"),
                              (f"{read}_analysis_seconds", "Préparation"),
                              (f"{read}_visualization_seconds", "Rendu et sauvegarde SVG")):
            ax.plot(nodes, medians(metric), "o-", label=label)
        format_axis(ax, title, "Temps médian (s)", log_y=True)
    save(fig, "workflow_times.svg")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(nodes, medians("io_share_percent"), "o-")
    ax.set_ylim(bottom=0)
    format_axis(ax, "Part des E/S binaires dans le workflow ad-hoc", "Part médiane (%)")
    save(fig, "io_share.svg")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(nodes, medians("snapshot_mb"), "o-", label="Snapshots avec maillage")
    ax.plot(nodes, medians("sismogram_mb"), "s-", label="Sismogrammes")
    format_axis(ax, "Volumes binaires écrits", "Volume (MB)", log_y=True)
    save(fig, "volumes.svg")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, label, color in (("snapshot", "Snapshots", "C0"), ("sismogram", "Sismogrammes", "C1")):
        ax.plot(nodes, medians(f"theoretical_{key}_mb"), color=color, label=f"{label} · modèle")
        ax.plot(nodes, medians(f"{key}_mb"), "o", color=color, fillstyle="none",
                markersize=9, label=f"{label} · mesures")
    format_axis(ax, "Modèle de stockage et volumes mesurés", "Volume (MB)", log_y=True)
    save(fig, "volume_model.svg")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(nodes, medians("snapshot_write_gbps"), "o-", label="Écriture")
    ax.plot(nodes, medians("snapshot_read_gbps"), "s-", label="Lecture")
    ax.set_ylim(bottom=0)
    format_axis(ax, "Débits effectifs des snapshots avec maillage", "Débit médian (GB/s)")
    save(fig, "throughput.svg")


def save_examples(directory, figures, steps, dt):
    """Keep the first S/M/L trial at the same physical times, outside timing."""
    shutil.copyfile(directory / "sismos.svg", figures / f"sismos_{directory.name}.svg")
    if len(steps) < 3:
        for step in steps:
            shutil.copyfile(directory / "figures" / f"snapshot_{step}.svg",
                            figures / f"snapshot_{step}_{directory.name}.svg")
        return
    # The default 5 Hz source peaks at 0.2 s. Show the outgoing wave afterwards.
    selected = [min(steps, key=lambda i: abs((i + 1) * dt - t)) for t in (0.4, 0.6, 0.8)]
    if len(set(selected)) < 3:
        selected = [steps[0], steps[len(steps) // 2], steps[-1]]
    script = Path(__file__).resolve().parents[1] / "visualisation" / "visualize_propagation.py"
    target = figures / f"propagation_{directory.name}.svg"
    run_command([sys.executable, str(script), "snapshots", "--steps", *map(str, selected),
                 "--dt", str(dt), "--output", str(target)], directory, "propagation")
    if not target.stat().st_size:
        raise ValueError(f"Figure de propagation vide : {target}")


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
        interval = config["parameters"]["snap-time-interval"]
        peak = raw_run_bytes(config, sizes[-1][1], "both", interval, extra_step=True)
        output, work = start_campaign("tp1-ad-hoc", config, peak)
        visualizer = str(Path(__file__).resolve().parents[1] / "visualisation" / "visualize.py")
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
                           "--method", "sem", "--implem", "makutu"]
                for name, value in config["parameters"].items():
                    command.extend([f"--{name}", str(value)])
                command.extend(["--recepteur", str(output / "receivers.txt"),
                                "--is-snapshots", "--snap-folder", "snapshots"])
                start = perf_counter()
                run_command(command, directory, "simulation")
                run_command([sys.executable, visualizer, "snapshots", "snapshots",
                             "--out-dir", "figures"], directory, "snapshots")
                run_command([sys.executable, visualizer, "sismos", "sismos.bin",
                             "--output", "sismos.svg"], directory, "sismos")
                elapsed = perf_counter() - start
                nodes = (size * config["parameters"]["order"] + 1) ** 3
                values = read_metrics(directory / "metrics.json", elapsed, nodes)
                records.append({"size": case, "elements": size, "nodes": nodes, "repeat": repeat, **values})
                summary = save_results(records, output)
                sim = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))["simulation"]
                steps = range(0, sim["sample_count"], sim["snapshot_interval"])
                if case in CASES and repeat == 1:
                    save_examples(directory, output / "figures", steps, sim["dt_seconds"])
                finish_trial(directory, output, render_steps=steps)
        plot_summary(summary, output / "figures", plt)
        finish_campaign(output, work, len(sizes) * config["repetitions"])
        print(f"Résultats, synthèse et figures : {output}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
