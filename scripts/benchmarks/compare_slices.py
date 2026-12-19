"""Compare full snapshots and binary XY slices with the same three rendered times.

python3 scripts/benchmarks/compare_slices.py scripts/benchmarks/config.json
"""

import argparse
from ctypes import c_float
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from common import (PROJECT_ROOT, checkpoint_csv, check_storage, finish_campaign, finish_trial,
                    get_sizes, load_config, probe, run_command, start_campaign, summarize)
from compare import number
from estimate_storage import sample_count, snapshot_storage_bytes


VISUALIZER = PROJECT_ROOT / "scripts/visualisation/visualize.py"
KINDS = ("snapshots", "slices")


def measure(config, size, kind, directory, steps, render_steps):
    params = config["parameters"]
    side = params["order"] * size + 1
    sliced = kind == "slices"
    nodes = side ** (2 if sliced else 3)
    expected_bytes = snapshot_storage_bytes(nodes, len(steps))
    check_storage(config, expected_bytes)
    directory.mkdir()
    z = c_float(params["lz"]).value / 2
    cmd = [config["executable"], "--outputs", "snapshots", "--mode", "ad-hoc",
           "--ex", str(size), "--ey", str(size), "--ez", str(size),
           "--mesh", "cartesian", "--method", "sem", "--implem", "makutu",
           "--snap-folder", "snapshots", "--fsync-outputs"]
    for key, value in params.items():
        cmd.extend([f"--{key}", str(value)])
    plot = [sys.executable, str(VISUALIZER), kind, "snapshots", "--out-dir", "figures",
            "--steps", *map(str, render_steps)]
    if sliced:
        cmd.extend(["--slice-bin", "--slice-plane", "xy", "--slice-position", str(z)])
    else:
        cmd.append("--is-snapshots")
        plot.extend(["--z", str(z)])

    # Include process startup and immediate rereading, exclude validation and cleanup.
    start = perf_counter()
    run_command(cmd, directory, "simulation")
    run_command(plot, directory, kind)
    elapsed = perf_counter() - start

    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    sim = report["simulation"]
    expected = {"outputs": "snapshots", "receiver_count": 0, "node_count": side**3, "fsync_outputs": True,
                "order": params["order"], "sample_count": steps.stop,
                "dt_seconds": c_float(params["dt"]).value, "snapshot_interval": steps.step,
                "snapshot_count": 0 if sliced else len(steps)}
    for key, value in expected.items():
        if sim[key] != value:
            raise ValueError(f"{directory} : {key} = {sim[key]}, attendu {value}")
    folder = directory / "snapshots"
    prefix = "slice" if sliced else "snapshot"
    mesh = folder / ("slice_mesh.bin" if sliced else "mesh.bin")
    fields = [folder / f"{prefix}_{step}.bin" for step in steps]
    mesh_bytes = mesh.stat().st_size
    field_sizes = [path.stat().st_size for path in fields]
    measured_bytes = mesh_bytes + sum(field_sizes)
    if (set(folder.iterdir()) != {mesh, *fields} or mesh_bytes != nodes * 12
            or set(field_sizes) != {nodes * 4}):
        raise ValueError(f"Maillage, pas ou tailles de fichiers incorrects dans {folder}")
    # Check the actual GLL plane outside the timers, including off-grid midpoints.
    levels = np.memmap(mesh, dtype="=f4", mode="r", shape=(nodes, 3))[:, 2]
    if sliced:
        data = report["binary_slices"]
        position = data["position"]
        if (data["plane"] != "xy" or data["node_count"] != nodes
                or data["slice_count"] != len(steps) or not np.all(levels == position)):
            raise ValueError(f"Coupe XY incohérente dans {directory}")
        extraction = number(data["extraction_seconds"], "extraction_seconds")
        write = data["write_seconds"]
        sync = data["fsync_seconds"]
        volume = data["size_mb"]
    else:
        levels = np.unique(levels)
        position = float(levels[np.argmin(abs(levels - z))])
        extraction = 0.0
        # The existing snapshot timer includes any packing required by the backend.
        write = sim["snapshot_write_seconds"]
        sync = sim["snapshot_fsync_seconds"]
        volume = sim["snapshot_mb"]
    if round(volume * 1e6) != measured_bytes or measured_bytes != expected_bytes:
        raise ValueError(f"Volume incohérent dans {directory}")
    visual = report["ad_hoc"]["visualization"][kind]
    times = {key: number(visual[key], key) for key in
             ("read_seconds", "preparation_seconds", "render_seconds")}
    write = number(write, "write_seconds")
    sync = number(sync, "fsync_seconds")
    return {"position_z": position, "output_nodes": nodes, "output_count": len(steps),
            "rendered_count": len(render_steps), "rendered_steps": " ".join(map(str, render_steps)),
            "field_bytes": field_sizes[0], "volume_mb": measured_bytes / 1e6,
            "extraction_seconds": extraction, "write_seconds": write, "fsync_seconds": sync,
            "persistence_seconds": write + sync,
            **times, "visualization_seconds": times["preparation_seconds"] + times["render_seconds"],
            "simulation_seconds": number(sim["total_seconds"], "total_seconds"),
            "workflow_seconds": elapsed}


def paired_results(records):
    pairs = {}
    for row in records:
        key = (row["case"], row["elements"], row["repeat"])
        pair = pairs.setdefault(key, {})
        if row["kind"] in pair:
            raise ValueError(f"Essai dupliqué pour {key}")
        pair[row["kind"]] = row
    for (case, size, repeat), pair in pairs.items():
        if set(pair) != set(KINDS):
            raise ValueError(f"Paire slice/snapshot incomplète pour {case}, N={size}, essai {repeat}")
        full, cut = pair["snapshots"], pair["slices"]
        saved = full["persistence_seconds"] - cut["persistence_seconds"]
        yield {"case": case, "elements": size, "repeat": repeat,
               "volume_ratio": full["volume_mb"] / cut["volume_mb"],
               "saved_field_bytes": full["field_bytes"] - cut["field_bytes"],
               "saved_write_seconds": saved,
               "extraction_seconds": cut["extraction_seconds"],
               "net_output_seconds": saved - cut["extraction_seconds"],
               "saved_read_seconds": full["read_seconds"] - cut["read_seconds"],
               "saved_workflow_seconds": full["workflow_seconds"] - cut["workflow_seconds"]}


def summary_rows(records, pairs):
    groups = {}
    for row in records:
        groups.setdefault((row["case"], row["elements"], row["kind"]), []).append(row)
    for (case, size, kind), trials in groups.items():
        for metric in ("volume_mb", "field_bytes", "extraction_seconds", "write_seconds", "fsync_seconds",
                       "persistence_seconds", "read_seconds",
                       "preparation_seconds", "render_seconds", "visualization_seconds",
                       "simulation_seconds", "workflow_seconds"):
            yield {"case": case, "elements": size, "kind": kind, "metric": metric,
                   "unit": {"volume_mb": "MB", "field_bytes": "bytes"}.get(metric, "s"),
                   **summarize(row[metric] for row in trials)}
    for case, size, kind in groups:
        if kind != "slices":
            continue
        matching = [p for p in pairs if p["case"] == case and p["elements"] == size]
        for metric in ("volume_ratio", "saved_field_bytes", "saved_write_seconds", "net_output_seconds",
                       "saved_read_seconds", "saved_workflow_seconds"):
            yield {"case": case, "elements": size, "kind": "paired", "metric": metric,
                   "unit": {"volume_ratio": "ratio", "saved_field_bytes": "bytes"}.get(metric, "s"),
                   **summarize(row[metric] for row in matching)}


def plot_results(summary, figures, rendered_count, plt):
    sizes = sorted({row["elements"] for row in summary})

    def draw(ax, title, metric, ylabel="Temps médian (s)", log=False):
        series = [("snapshots", metric, "Snapshot 3D"), ("slices", metric, "Slice 2D")]
        if metric == "extraction_seconds":
            series = [("paired", "saved_write_seconds", "Écriture économisée"),
                      ("slices", metric, "Extraction 2D")]
        if metric == "saved_workflow_seconds":
            series = [("paired", metric, "Snapshot 3D moins slice 2D")]
        for (kind, key, label), style, color in zip(series, ("o-", "^--"), ("#2878b5", "#d66a14")):
            rows = sorted((r for r in summary if r["kind"] == kind and r["metric"] == key),
                          key=lambda r: r["elements"])
            ax.plot([r["elements"] for r in rows], [r["median"] for r in rows],
                    style, color=color, label=label, linewidth=2)
            ax.fill_between([r["elements"] for r in rows], [r["min"] for r in rows],
                            [r["max"] for r in rows], color=color, alpha=.16, linewidth=0)
        ax.set(title=title, xlabel="Éléments par direction N", ylabel=ylabel)
        if len(sizes) <= 12:
            ax.set_xticks(sizes)
        if log:
            ax.set_yscale("log")
        elif metric in ("extraction_seconds", "saved_workflow_seconds"):
            ax.axhline(0, color="0.5", linewidth=.8)
        else:
            ax.set_ylim(0, 1.1 * ax.dataLim.ymax if ax.dataLim.ymax > 0 else 1)
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False, handlelength=3)

    for name, title, metric in (
        ("volume", "Volume binaire par simulation", "volume_mb"),
        ("write", "Écriture des sorties avec fsync", "persistence_seconds"),
        ("extraction", "Coût de l’extraction et gain sur l’écriture", "extraction_seconds"),
        ("total", f"Temps gagné · simulation et rendu de {rendered_count} instants", "saved_workflow_seconds"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        draw(ax, title, metric, "Volume (MB)" if name == "volume" else "Temps (s)",
             log=name == "volume")
        fig.savefig(figures / f"slice_{name}.pdf")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    draw(axes[0], "Relecture immédiate des données", "read_seconds")
    draw(axes[1], "Préparation et rendu SVG", "visualization_seconds")
    fig.savefig(figures / "slice_postprocessing.pdf")
    plt.close(fig)


def run(config, plt):
    help_text = subprocess.check_output([config["executable"], "--help"], text=True)
    if any(flag not in help_text for flag in ("--slice-bin", "--fsync-outputs")):
        raise ValueError("Recompiler semproxy avec --slice-bin et --fsync-outputs")
    if config["repetitions"] < 5:
        raise ValueError("La comparaison des slices demande au moins cinq paires par taille")
    params = config["parameters"]
    sizes = get_sizes(config)
    steps = range(0, sample_count(params), params["snap-time-interval"])
    render_steps = (steps[0], steps[len(steps) // 2], steps[-1]) if len(steps) >= 3 else tuple(steps)
    peak = snapshot_storage_bytes((params["order"] * sizes[-1][1] + 1)**3, len(steps))
    output, work = start_campaign("slice-vs-snapshot", config, peak)
    env_path = output / "environment.json"
    info = json.loads(env_path.read_text(encoding="utf-8"))
    info.update(filesystem_df=probe("df", "-T", str(work)), rendered_steps=render_steps,
                cache_policy="Écritures binaires suivies de fsync. Relecture immédiate sans purge du cache.",
                timing="Temps mural de la simulation et du rendu aux instants sélectionnés.")
    env_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    records = []
    for case, size in sizes:
        for repeat in range(1, config["repetitions"] + 1):
            pair = {}
            for kind in (KINDS if repeat % 2 else reversed(KINDS)):
                print(f"{case} N={size} essai {repeat} — {kind}", flush=True)
                directory = work / f"{case}-n{size}-run{repeat:02d}-{kind}"
                values = measure(config, size, kind, directory, steps, render_steps)
                pair[kind] = values
                if len(pair) == 2 and pair["snapshots"]["position_z"] != pair["slices"]["position_z"]:
                    raise ValueError(f"Plans différents pour N={size}, essai {repeat}")
                records.append({"case": case, "elements": size, "repeat": repeat,
                                "kind": kind, **values})
            checkpoint_csv(output / "runs.csv", records)
            pairs = list(paired_results(records))
            checkpoint_csv(output / "paired_gains.csv", pairs)
            for kind in KINDS:
                directory = work / f"{case}-n{size}-run{repeat:02d}-{kind}"
                if kind == "slices":
                    # The full set was validated by measure. Only selected fields have renders.
                    selected = set(render_steps)
                    for step in steps:
                        if step not in selected:
                            (directory / "snapshots" / f"slice_{step}.bin").unlink()
                finish_trial(directory, output, render_steps=render_steps, render_kind=kind)
    summary = list(summary_rows(records, pairs))
    checkpoint_csv(output / "summary.csv", summary)
    plot_results(summary, output / "figures", len(render_steps), plt)
    finish_campaign(output, work, 2 * len(sizes) * config["repetitions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        run(load_config(args.config), plt)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
