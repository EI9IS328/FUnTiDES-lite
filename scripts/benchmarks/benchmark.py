import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
from statistics import median
import subprocess
import sys
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"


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


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if set(config) != {"executable", "receivers", "repetitions", "parameters", "sizes"}:
        raise ValueError("Champs attendus : executable, receivers, repetitions, parameters, sizes")
    if type(config["repetitions"]) is not int or config["repetitions"] < 2:
        raise ValueError("repetitions doit être un entier >= 2 pour mesurer la dispersion")
    sizes = config["sizes"]
    if set(sizes) != {"S", "M", "L"} or any(
        type(size) is not int or size <= 0 for size in sizes.values()
    ):
        raise ValueError("S, M et L doivent être des entiers strictement positifs")
    if not sizes["S"] < sizes["M"] < sizes["L"]:
        raise ValueError("Les tailles doivent respecter S < M < L")
    parameters = config["parameters"]
    if set(parameters) != {"order", "lx", "ly", "lz", "dt", "timemax", "snap-time-interval"}:
        raise ValueError("Paramètres attendus : order, lx, ly, lz, dt, timemax, snap-time-interval")
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
           for value in parameters.values()):
        raise ValueError("Les paramètres doivent être des nombres finis strictement positifs")
    if type(parameters["order"]) is not int or parameters["order"] not in (1, 2, 3):
        raise ValueError("order doit être 1, 2 ou 3")
    if type(parameters["snap-time-interval"]) is not int:
        raise ValueError("snap-time-interval doit être un entier")
    if parameters["timemax"] < parameters["dt"]:
        raise ValueError("timemax doit permettre au moins un pas de temps")
    for key in ("executable", "receivers"):
        target = (path.parent / config[key]).resolve()
        if not target.is_file():
            raise ValueError(f"Fichier introuvable : {target}")
        config[key] = str(target)
    if not os.access(config["executable"], os.X_OK):
        raise ValueError("Le programme indiqué dans executable n'est pas exécutable")
    return config


def environment(executable):
    """Conserver la machine et les réglages de compilation, sans les modifier."""
    info = {
        "machine": platform.node(),
        "system": platform.platform(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "build": {},
        "gpu": None,
    }
    cache = Path(executable).parent.parent / "CMakeCache.txt"
    if cache.is_file():
        keys = {"CMAKE_BUILD_TYPE", "USE_KOKKOS", "USE_VECTOR",
                "ENABLE_CUDA", "Kokkos_ENABLE_OPENMP"}
        for line in cache.read_text(encoding="utf-8").splitlines():
            key = line.split(":", 1)[0]
            if key in keys and "=" in line:
                info["build"][key] = line.split("=", 1)[1]
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        info["gpu"] = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass  # Le TP autorise aussi le CPU si aucun GPU n'est disponible.
    return info


def run_command(command, directory, name):
    log_path = directory / f"{name}.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write(shlex.join(command) + "\n")
        log.flush()
        try:
            subprocess.run(command, cwd=directory, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Échec de {name} ; consulter {log_path}") from error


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


def summarize(records, config, output):
    summary = {}
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["size", "nodes", "metric", "median", "min", "max", "unit"])
        for case in ("S", "M", "L"):
            nodes = (config["sizes"][case] * config["parameters"]["order"] + 1) ** 3
            summary[case] = {}
            for name in records[case][0]:
                values = [record[name] for record in records[case]]
                stats = (median(values), min(values), max(values))
                summary[case][name] = stats
                unit = {"mb": "MB", "seconds": "s", "ratio": "ratio",
                        "percent": "%", "gbps": "GB/s"}[name.rsplit("_", 1)[-1]]
                writer.writerow([case, nodes, name, *stats, unit])
    return summary


def plot_summary(summary, config, output, plt):
    cases = ("S", "M", "L")
    nodes = [(config["sizes"][case] * config["parameters"]["order"] + 1) ** 3 for case in cases]

    def medians(name):
        return [summary[case][name][0] for case in cases]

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

        output = RESULTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
        output.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(config["receivers"], output / "receivers.txt")
        config["receivers"] = str(output / "receivers.txt")
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        (output / "environment.json").write_text(
            json.dumps(environment(config["executable"]), indent=2) + "\n", encoding="utf-8"
        )
        visualizer = str(Path(__file__).resolve().parents[1] / "visualisation" / "visualize.py")
        records = {case: [] for case in ("S", "M", "L")}
        for case in ("S", "M", "L"):
            size = config["sizes"][case]
            for repeat in range(1, config["repetitions"] + 1):
                directory = output / case / f"run_{repeat:02d}"
                directory.mkdir(parents=True)
                print(f"{case} : essai {repeat}/{config['repetitions']} — {directory}", flush=True)
                command = [config["executable"], "--ex", str(size), "--ey", str(size),
                           "--ez", str(size), "--mesh", "cartesian",
                           "--method", "sem", "--implem", "makutu"]
                for name, value in config["parameters"].items():
                    command.extend([f"--{name}", str(value)])
                command.extend(["--recepteur", config["receivers"],
                                "--is-snapshots", "--snap-folder", "snapshots"])
                start = perf_counter()
                run_command(command, directory, "simulation")
                run_command([sys.executable, visualizer, "snapshots", "snapshots",
                             "--out-dir", "figures"], directory, "snapshots")
                run_command([sys.executable, visualizer, "sismos", "sismos.bin",
                             "--output", "sismos.svg"], directory, "sismos")
                elapsed = perf_counter() - start
                nodes = (size * config["parameters"]["order"] + 1) ** 3
                records[case].append(read_metrics(directory / "metrics.json", elapsed, nodes))
        summary = summarize(records, config, output)
        plot_summary(summary, config, output, plt)
        print(f"Résultats, synthèse et figures : {output}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
