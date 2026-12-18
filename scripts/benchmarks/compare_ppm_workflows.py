#!/usr/bin/env python3
"""Compare offline and in-situ workflows producing P6 images on the host.

Build the semproxy and render_slice_ppm targets, then run this script with
scripts/benchmarks/config.json. Raw intermediate slices and P6 files are
validated and removed after each complete pair.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np

from common import (CASES, checkpoint_csv, check_storage, finish_campaign, get_sizes,
                    load_config, probe, run_command, start_campaign, summarize)
from compare import number
from compare_ppm_formats import PIXELS, PPM_DIMENSIONS
from estimate_storage import sample_count, snapshot_storage_bytes


MODES = ("ad-hoc", "in-situ")
HEADER = b"P6" + PPM_DIMENSIONS
FRAME_BYTES = len(HEADER) + 3 * PIXELS


def measure(config, renderer, size, mode, directory, steps):
    params = config["parameters"]
    count = (params["order"] * size + 1)**2
    raw_bytes = snapshot_storage_bytes(count, len(steps)) if mode == "ad-hoc" else 0
    check_storage(config, raw_bytes + FRAME_BYTES * len(steps))
    directory.mkdir()
    cmd = [config["executable"], "--mode", "ad-hoc", "--outputs", "snapshots", "--quiet-steps",
           "--mesh", "cartesian", "--method", "sem", "--implem", "makutu",
           "--ex", str(size), "--ey", str(size), "--ez", str(size),
           "--slice-plane", "xy", "--fsync-outputs"]
    for key, value in params.items():
        cmd.extend([f"--{key}", str(value)])
    if mode == "ad-hoc":
        cmd.extend(["--slice-bin", "--snap-folder", "binary"])
    else:
        cmd.extend(["--is-slices", "--ppm-format", "p6", "--snap-folder", "images"])
    start = perf_counter()
    run_command(cmd, directory, "simulation")
    simulation_wall = perf_counter() - start
    if mode == "ad-hoc":
        run_command([str(renderer), "binary", "images", "--fsync-outputs"], directory, "render")
    workflow = perf_counter() - start

    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    sim = report["simulation"]
    if (sim["outputs"] != "snapshots" or report["in_situ"] is not None or
            sim["receiver_count"] != 0 or sim["sample_count"] != steps.stop or
            sim["snapshot_count"] != 0 or sim["snapshot_interval"] != steps.step or
            sim["node_count"] != (params["order"] * size + 1)**3 or sim["fsync_outputs"] is not True):
        raise ValueError(f"Configuration inattendue dans {directory}")
    files = [directory / "metrics.json", directory / "simulation.log"]
    if mode == "ad-hoc":
        raw = report["binary_slices"]
        binary = directory / "binary"
        mesh = binary / "slice_mesh.bin"
        fields = [binary / f"slice_{step}.bin" for step in steps]
        if (set(binary.iterdir()) != {mesh, *fields} or mesh.stat().st_size != count * 12 or
                any(field.stat().st_size != count * 4 for field in fields) or
                raw["plane"] != "xy" or raw["slice_count"] != len(steps) or
                raw["node_count"] != count or round(raw["size_mb"] * 1e6) != raw_bytes):
            raise ValueError(f"Sorties binaires incohérentes dans {directory}")
        log = directory / "render.log"
        ppm = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        (directory / "render_metrics.json").write_text(json.dumps(ppm, indent=2) + "\n", encoding="utf-8")
        files.extend([mesh, *fields, log, directory / "render_metrics.json"])
        if ppm["position"] != raw["position"]:
            raise ValueError(f"Plan XY du rendu incohérent dans {directory}")
        extraction = number(raw["extraction_seconds"], "extraction_seconds")
        raw_write = number(raw["write_seconds"], "binary_write_seconds")
        raw_sync = number(raw["fsync_seconds"], "binary_fsync_seconds")
    else:
        ppm = report["ppm"]
        extraction = number(ppm["extraction_seconds"], "extraction_seconds")
        raw_write = raw_sync = 0.0

    images = [directory / "images" / f"slice_{step}.ppm" for step in steps]
    if (set((directory / "images").iterdir()) != set(images) or ppm["frames"] != len(steps) or
            ppm["size_bytes"] != FRAME_BYTES * len(steps)):
        raise ValueError(f"Images manquantes ou métriques incohérentes dans {directory}")
    for path in images:
        with path.open("rb") as source:
            if source.read(len(HEADER)) != HEADER or path.stat().st_size != FRAME_BYTES:
                raise ValueError(f"Image P6 invalide : {path}")
    if mode == "in-situ" and round(sim["snapshot_mb"] * 1e6) != ppm["size_bytes"]:
        raise ValueError(f"Volume PPM incohérent dans {directory}")
    files.extend(images)
    return {
        "execution_space": sim["execution_space"], "position_z": ppm["position"], "images": len(steps),
        "simulation_wall_seconds": simulation_wall, "workflow_seconds": workflow,
        "read_seconds": number(ppm.get("read_seconds", 0), "read_seconds"),
        "extraction_seconds": extraction,
        "render_seconds": number(ppm["render_seconds"], "render_seconds"),
        "binary_write_seconds": raw_write, "binary_fsync_seconds": raw_sync,
        "binary_bytes": raw_bytes, "image_bytes": ppm["size_bytes"],
        "image_write_seconds": number(ppm["write_seconds"], "image_write_seconds"),
        "image_fsync_seconds": number(ppm["fsync_seconds"], "image_fsync_seconds"),
        "total_bytes": raw_bytes + ppm["size_bytes"],
    }, images, files


def compare_pixels(first, second):
    if len(first) != len(second) or [p.name for p in first] != [p.name for p in second]:
        raise ValueError("Les deux workflows ne produisent pas les mêmes instants")
    different_pixels = 0
    maximum_channel_error = 0
    identical_images = 0
    for a, b in zip(first, second):
        left = np.fromfile(a, dtype=np.uint8, offset=len(HEADER)).reshape(-1, 3)
        right = np.fromfile(b, dtype=np.uint8, offset=len(HEADER)).reshape(-1, 3)
        differences = np.abs(left.astype(np.int16) - right)
        different_pixels += np.count_nonzero(np.any(differences, axis=1))
        maximum_channel_error = max(maximum_channel_error, int(differences.max()))
        identical_images += int(not np.any(differences))
    return {"identical_images": identical_images, "different_pixels": different_pixels,
            "different_pixel_percent": 100 * different_pixels / (len(first) * PIXELS),
            "maximum_channel_error": maximum_channel_error}


def archive(directory, output, files):
    paths = list(directory.rglob("*"))
    if any(p.is_symlink() for p in paths) or {p for p in paths if p.is_file()} != set(files):
        raise ValueError(f"Fichiers inattendus dans {directory}, nettoyage refusé")
    target = output / directory.name
    target.mkdir()
    for path in files:
        if path.suffix in (".json", ".log"):
            shutil.copyfile(path, target / path.name)
    for path in files:
        path.unlink()
    for path in (directory / "images", directory / "binary", directory):
        if path.is_dir():
            path.rmdir()


def summaries(records, pairs):
    timings = ("workflow_seconds", "simulation_wall_seconds", "read_seconds", "extraction_seconds",
               "render_seconds", "binary_write_seconds", "binary_fsync_seconds",
               "image_write_seconds", "image_fsync_seconds", "binary_bytes", "image_bytes", "total_bytes")
    rows = []
    for case in CASES:
        matched = [p for p in pairs if p["case"] == case]
        for mode in MODES:
            group = [r for r in records if r["case"] == case and r["mode"] == mode]
            for metric in timings:
                rows.append(dict(case=case, size=group[0]["size"], mode=mode, metric=metric,
                                 **summarize(r[metric] for r in group)))
        for metric in ("gain_percent", "different_pixel_percent", "maximum_channel_error"):
            rows.append(dict(case=case, size=matched[0]["size"], mode="paired", metric=metric,
                             **summarize(p[metric] for p in matched)))
    return rows


def plot_results(summary, figures):
    import matplotlib.pyplot as plt

    sizes = [next(r["size"] for r in summary if r["case"] == case) for case in CASES]
    colors = {"ad-hoc": "#2878b5", "in-situ": "#d66a14", "paired": "#2878b5"}

    def get(mode, metric, key="median"):
        return [next(r[key] for r in summary if r["case"] == case and
                     r["mode"] == mode and r["metric"] == metric) for case in CASES]

    def decorate(ax, label):
        ax.set(xlabel="Éléments par direction N", ylabel=label)
        ax.set_xticks(sizes)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)

    def series(ax, mode, metric, label, style):
        ax.plot(sizes, get(mode, metric), style, color=colors[mode], label=label)
        ax.fill_between(sizes, get(mode, metric, "min"), get(mode, metric, "max"),
                        color=colors[mode], alpha=.16, linewidth=0)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle("Workflow d’images P6 (médiane et min–max)")
    for mode, style in zip(MODES, ("o-", "s--")):
        series(axes[0], mode, "workflow_seconds", mode, style)
    axes[0].set_ylim(bottom=0)
    axes[1].axhline(0, color="0.5", linestyle=":")
    series(axes[1], "paired", "gain_percent", "Médiane et min–max", "o-")
    for ax, label in zip(axes, ("Temps total (s)", "Gain de temps en in-situ (%)")):
        decorate(ax, label)
        ax.legend(frameon=False)
    fig.savefig(figures / "ppm_workflow_times.svg")
    plt.close(fig)

    fig, (ax, saved) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    indices = range(len(sizes))
    for mode, shift in zip(MODES, (-.19, .19)):
        x = [i + shift for i in indices]
        image = np.array(get(mode, "image_bytes")) / 1e6
        raw = np.array(get(mode, "binary_bytes")) / 1e6
        ax.bar(x, image, width=.36, color=colors[mode], label=f"Images · {mode}")
        if mode == "ad-hoc":
            ax.bar(x, raw, bottom=image, width=.36, color="#98b9d1", label="Coupes binaires · ad-hoc")
    decorate(ax, "Volume écrit (MB)")
    ax.set_xticks(list(indices), sizes)
    ax.set_xlim(-.5, len(sizes) - .5)
    ax.set_title("Données écrites pour produire les images P6")
    ax.legend(frameon=False)
    ad_bytes = np.array(get("ad-hoc", "total_bytes"))
    in_bytes = np.array(get("in-situ", "total_bytes"))
    saved.plot(sizes, 100 * (ad_bytes - in_bytes) / ad_bytes, "o-", color="#2878b5")
    saved.set_title("Réduction du volume total écrit")
    saved.set_ylim(bottom=0)
    decorate(saved, "Volume économisé (%)")
    fig.savefig(figures / "ppm_workflow_volumes.svg")
    plt.close(fig)


def run(config):
    renderer = Path(config["executable"]).with_name("render_slice_ppm")
    if not renderer.is_file():
        raise ValueError("Compiler la cible render_slice_ppm dans le même build Release que semproxy")
    help_text = probe(config["executable"], "--help") or ""
    if any(flag not in help_text for flag in ("--slice-bin", "--is-slices", "--fsync-outputs", "--quiet-steps")):
        raise ValueError("Recompiler semproxy pour la comparaison des workflows PPM")
    if config["repetitions"] < 5:
        raise ValueError("Le benchmark demande au moins cinq paires par taille")
    params = config["parameters"]
    steps = range(0, sample_count(params), params["snap-time-interval"])
    points = (params["order"] * config["sizes"]["L"] + 1)**2
    # Keep both image sets until the pair has been validated.
    peak = snapshot_storage_bytes(points, len(steps)) + 2 * len(steps) * FRAME_BYTES
    output, work = start_campaign("ppm-workflows", config, peak)
    metadata_path = output / "environment.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update(
        filesystem_df=probe("df", "-T", str(work)), renderer=str(renderer),
        cache_policy="Coupes et images synchronisées (fsync). Relecture immédiate sans purge du cache.",
        timing="Temps mural simulation + rendu ad-hoc si nécessaire. Contrôles de pixels et nettoyage exclus.",
        rendering="Plan XY, P6 512 × 512, interpolation et palette C++ communes, rendu sur l'hôte.",
        pixel_validation="Comparaison des canaux RGB. Des simulations indépendantes peuvent différer par arrondi.",
    )
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    records, pairs = [], []
    for case, size in get_sizes(config, CASES):
        for repeat in range(1, config["repetitions"] + 1):
            order = MODES if repeat % 2 else tuple(reversed(MODES))
            images, files, directories, values = {}, {}, {}, {}
            for mode in order:
                print(f"{case} N={size}, paire {repeat}/{config['repetitions']}, {mode}", flush=True)
                directories[mode] = work / f"{case}-n{size}-run{repeat:02d}-{mode}"
                values[mode], images[mode], files[mode] = measure(
                    config, renderer, size, mode, directories[mode], steps)
                records.append(dict(case=case, size=size, repeat=repeat, mode=mode, **values[mode]))
            ad, insitu = (values[mode] for mode in MODES)
            if ad["position_z"] != insitu["position_z"] or ad["execution_space"] != insitu["execution_space"]:
                raise ValueError(f"Plan ou backend différent pour {case}, paire {repeat}")
            pairs.append({"case": case, "size": size, "repeat": repeat,
                          "gain_percent": 100 * (ad["workflow_seconds"] - insitu["workflow_seconds"])
                          / ad["workflow_seconds"],
                          **compare_pixels(images["ad-hoc"], images["in-situ"])})
            checkpoint_csv(output / "runs.csv", records)
            checkpoint_csv(output / "pairs.csv", pairs)
            for mode in MODES:
                archive(directories[mode], output, files[mode])
    summary = summaries(records, pairs)
    checkpoint_csv(output / "summary.csv", summary)
    plot_results(summary, output / "figures")
    finish_campaign(output, work, 2 * len(CASES) * config["repetitions"])
    print(f"Résultats PPM dans {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        run(load_config(args.config))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
