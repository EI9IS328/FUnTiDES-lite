"""Measure peak map overhead and sampling error on S, M and L.

python3 scripts/benchmarks/benchmark_peak.py scripts/benchmarks/compare_config.json
"""

import argparse
from ctypes import c_float
import json
from math import gcd
from pathlib import Path
import subprocess
import sys

from common import (CASES, PROJECT_ROOT, check_storage, environment, finish_campaign,
                    finish_trial, get_sizes, load_config, run_command, start_campaign,
                    summarize, write_csv)
from compare import number
from estimate_storage import sample_count, snapshot_storage_bytes

sys.path.insert(0, str(PROJECT_ROOT))
from scripts.visualisation.visualize import compare_peak, plot_peak
import matplotlib.pyplot as plt


def storage_bytes(params, size, cadence):
    """One shared mesh, one final peak field and optionally raw snapshots."""
    nodes = (params["order"] * size + 1)**3
    count = len(range(0, sample_count(params), cadence)) if cadence else 0
    return snapshot_storage_bytes(nodes, count + 1)


def simulate(config, size, directory, kind, cadence=None):
    params = config["parameters"].copy()
    peak = kind != "baseline"
    if cadence:
        params["snap-time-interval"] = cadence
    check_storage(config, storage_bytes(params, size, cadence) if peak else 0)
    directory.mkdir()
    # --peak-pressure updates every step. Keep the unrelated TP2 analyses off.
    cmd = [config["executable"], "--outputs", "snapshots", "--mode", "ad-hoc",
           "--ex", str(size), "--ey", str(size), "--ez", str(size),
           "--mesh", "cartesian", "--method", "sem", "--implem", "makutu",
           "--snap-folder", "snapshots"]
    for key, value in params.items():
        cmd.extend([f"--{key}", str(value)])
    if peak:
        cmd.append("--peak-pressure")
    if cadence:
        cmd.append("--is-snapshots")
    run_command(cmd, directory, "simulation")

    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    sim = report["simulation"]
    nodes = (params["order"] * size + 1)**3
    steps = sample_count(params)
    count = len(range(0, steps, cadence)) if cadence else 0
    expected = {"outputs": "snapshots", "receiver_count": 0, "node_count": nodes,
                "sample_count": steps, "order": params["order"], "snapshot_count": count,
                "snapshot_interval": params["snap-time-interval"], "dt_seconds": c_float(params["dt"]).value}
    for key, value in expected.items():
        if sim[key] != value:
            raise ValueError(f"{directory} : {key} = {sim[key]}, attendu {value}")
    if report["in_situ"] is not None or ("peak_pressure" in report) != peak:
        raise ValueError(f"Traitements incorrects dans {directory}")
    folder = directory / "snapshots"
    data = report.get("peak_pressure", {})
    if peak:
        if (data["field_bytes"] != 4 * nodes or data["host_buffer_bytes"] not in (0, 4 * nodes)
                or data["mesh_bytes"] != (0 if cadence else 12 * nodes)
                or (folder / "peak_pressure.bin").stat().st_size != 4 * nodes
                or (folder / "mesh.bin").stat().st_size != 12 * nodes):
            raise ValueError(f"Tailles de carte ou de maillage incohérentes dans {directory}")
    if (round(sim["snapshot_mb"] * 1e6) != snapshot_storage_bytes(nodes, count)
            or (not peak and folder.exists()) or (directory / "sismos.bin").exists()):
        raise ValueError(f"Sorties inattendues dans {directory}")
    total = number(sim["total_seconds"], "total_seconds")
    if total == 0:
        raise ValueError(f"Durée totale nulle dans {directory}")
    # The peak writer includes saveMesh() when no raw snapshots were requested.
    return {"node_count": nodes, "total_seconds": total,
            "compute_seconds": number(sim["compute_seconds"], "compute_seconds"),
            "update_seconds": number(data["update_seconds"], "update_seconds") if peak else 0,
            "host_copy_seconds": number(data["host_copy_seconds"], "host_copy_seconds") if peak else 0,
            "write_including_mesh_seconds": number(data["write_seconds"], "write_seconds") if peak else 0,
            "mesh_write_seconds": number(sim["mesh_write_seconds"], "mesh_write_seconds"),
            "field_bytes": data.get("field_bytes", 0), "host_buffer_bytes": data.get("host_buffer_bytes", 0),
            "mesh_bytes": data.get("mesh_bytes", 0)}


def summary_rows(records, snapshot_count):
    groups = {}
    for row in records:
        groups.setdefault((row["elements"], row["case"]), []).append(row)
    for (size, case), rows in sorted(groups.items()):
        info = {"case": case, "elements": size}
        times = {}
        for kind in ("baseline", "peak"):
            trials = [r for r in rows if r["kind"] == kind]
            times[kind] = {r["repeat"]: r["total_seconds"] for r in trials}
            if not trials or len(times[kind]) != len(trials):
                raise ValueError(f"Essai manquant ou en double pour N={size}, {kind}")
            for key in trials[0]:
                if key.endswith("_seconds"):
                    yield {**info, "kind": kind, "metric": key, "unit": "s",
                           **summarize(r[key] for r in trials)}
            if kind == "peak":
                # Each raw pressure field has the same float32 payload as the map.
                # No intermediate snapshots are written in the timed runs.
                for key, factor in (("field_bytes", 1), ("theoretical_snapshot_bytes", snapshot_count)):
                    yield {**info, "kind": kind, "metric": key, "unit": "bytes",
                           **summarize(r["field_bytes"] * factor for r in trials)}
        # Pair before aggregating. Negative differences due to noise are kept.
        if times["baseline"].keys() != times["peak"].keys():
            raise ValueError(f"Paires d'essais incomplètes pour N={size}")
        overhead = [100 * (times["peak"][i] - base) / base for i, base in times["baseline"].items()]
        yield {**info, "kind": "paired", "metric": "overhead_percent", "unit": "%",
               **summarize(overhead)}


def accuracy(config, case, size, directory, cadence, figures):
    reference = config["parameters"]["snap-time-interval"]
    steps = sample_count(config["parameters"])
    data = simulate(config, size, directory, "accuracy", cadence)
    folder = directory / "snapshots"
    for k in sorted(config["precision_intervals"]):
        if k % cadence:
            continue  # No ad-hoc k=1 measurement for L with the default configuration.
        if k == reference:
            stats = plot_peak(folder, k, None, figures, filename=f"peak_map_{case}.svg")
        else:
            stats = compare_peak(folder, k)[-1]
        count = len(range(0, steps, k))
        yield {"case": case, "elements": size, "node_count": data["node_count"],
               "saved_interval": cadence, "k": k, "sampled_count": count,
               "field_bytes": data["field_bytes"], "host_buffer_bytes": data["host_buffer_bytes"],
               "sampled_pressure_bytes": count * data["field_bytes"], **stats}


def plot_results(summary, precision, reference, figures):
    def save(fig, ax, name):
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        fig.savefig(figures / f"peak_{name}.svg")
        plt.close(fig)

    overhead = [r for r in summary if r["metric"] == "overhead_percent"]
    sizes = [r["elements"] for r in overhead]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(sizes, [r["median"] for r in overhead], "o-", color="#2878b5", linewidth=2)
    ax.fill_between(sizes, [r["min"] for r in overhead], [r["max"] for r in overhead],
                    color="#2878b5", alpha=.16, linewidth=0, label="Min–max")
    ax.axhline(0, color="0.35", linewidth=.8)
    ax.set(title="Surcoût de la carte d’amplitude maximale", ylabel="Surcoût médian (%)",
           xlabel="Éléments par direction N", xticks=sizes)
    ax.legend(frameon=False)
    save(fig, ax, "overhead")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for case, style, color in zip(CASES, ("o-", "^--", "s-."), ("#2878b5", "#d66a14", "#178566")):
        samples = [r for r in precision if r["case"] == case]
        label = f"{case} · N={samples[0]['elements']}"
        ax.plot([r["k"] for r in samples], [100 * r["normalized_rmse"] for r in samples],
                style, color=color, label=label, linewidth=2)
    ax.set(title="Erreur sur la carte 3D", xlabel="Intervalle entre snapshots (pas)",
           ylabel="RMSE normalisée (%)", xticks=sorted({r["k"] for r in precision}))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    save(fig, ax, "accuracy")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for metric, style, color, label in (
        ("field_bytes", "o-", "#2878b5", "Carte en mémoire"),
        ("theoretical_snapshot_bytes", "^--", "#d66a14", f"Snapshots sur disque · modèle à k={reference}"),
    ):
        volumes = [r["median"] / 1e6 for r in summary if r["metric"] == metric]
        ax.plot(sizes, volumes, style, color=color, label=label, linewidth=2)
    ax.set(title="Volume des champs de pression hors maillage", ylabel="Volume (Mo)", yscale="log",
           xlabel="Éléments par direction N", xticks=sizes)
    ax.legend(frameon=False)
    save(fig, ax, "memory")


def run(config):
    help_text = subprocess.check_output([config["executable"], "--help"], text=True)
    if "--peak-pressure" not in help_text:
        raise ValueError("Recompiler semproxy avec la prise en charge de --peak-pressure")
    sizes = get_sizes(config, CASES)
    params = config["parameters"]
    reference = params["snap-time-interval"]
    snapshot_count = len(range(0, sample_count(params), reference))
    # Only the three reference meshes write raw fields for accuracy checks.
    # For L, save the coarsest cadence that still covers all requested k > 1.
    intervals = [k for k in config["precision_intervals"] if k > 1]
    cadence = {"S": 1, "M": 1, "L": gcd(*intervals) if reference > 1 else 1}
    required = max(storage_bytes(params, size, cadence.get(case)) for case, size in sizes)
    info = environment(config, config["storage"]["directory"])
    info["timing"] = ("simulation.total_seconds de semproxy, initialisation et finalisation incluses, "
                      "hors metrics.json. Surcoût par paire. Essais de précision exclus.")
    output, work = start_campaign("peak-pressure", config, required, info)
    records, precision = [], []
    for case, size in sizes:
        for repeat in range(1, config["repetitions"] + 1):
            kinds = ("baseline", "peak") if repeat % 2 else ("peak", "baseline")
            for kind in kinds:
                print(f"{case} N={size} essai {repeat} — {kind}", flush=True)
                directory = work / f"{case}-n{size}-run{repeat:02d}-{kind}"
                data = simulate(config, size, directory, kind)
                records.append({"case": case, "elements": size, "repeat": repeat, "kind": kind, **data})
                write_csv(output / "runs.csv", records)
                finish_trial(directory, output, peak_pressure=kind == "peak")
            summary = list(summary_rows(records, snapshot_count))
            write_csv(output / "summary.csv", summary)

    for case, size in get_sizes(config, CASES):
        print(f"{case} N={size} — précision, sortie tous les {cadence[case]} pas", flush=True)
        directory = work / f"{case}-n{size}-accuracy"
        precision.extend(accuracy(config, case, size, directory, cadence[case], output / "figures"))
        write_csv(output / "precision.csv", precision)
        finish_trial(directory, output, peak_pressure=True)
    plot_results(summary, precision, reference, output / "figures")
    finish_campaign(output, work, 2 * len(sizes) * config["repetitions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        run(load_config(args.config, "compare"))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
