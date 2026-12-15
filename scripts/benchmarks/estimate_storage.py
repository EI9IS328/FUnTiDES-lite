"""Estimate raw binary storage for TP1 and TP2 without running simulations."""

import argparse
from ctypes import c_float
import math
from pathlib import Path

from common import CASES, get_sizes, load_config


def positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} doit être un entier positif")
    return value


def count_receivers(path):
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        values = [float(value) for value in line.split()]
        if len(values) != 3 or not all(map(math.isfinite, values)):
            raise ValueError(f"Position de récepteur invalide : {path}")
        count += 1
    return positive_integer(count, "Nombre de récepteurs")


def snapshot_storage_bytes(nodes, snapshots):
    """One float32 XYZ mesh per run, then one float32 pressure per node/output."""
    return nodes * (12 + 4 * snapshots) if snapshots else 0


def sample_count(params):
    """sem_proxy.cc divides two floats, then truncates the float result to int."""
    dt = c_float(params["dt"]).value
    duration = c_float(params["timemax"]).value
    if not (0 < dt <= duration < math.inf):
        raise ValueError("dt ou timemax hors plage float32")
    steps = c_float(duration / dt).value
    if steps >= 2**31:
        raise ValueError("Trop de pas pour le compteur entier du solveur")
    return int(steps)


def raw_run_bytes(config, size, kind, interval, *, extra_step=False):
    """Bytes simultaneously needed for a single ad-hoc trial."""
    params = config["parameters"]
    steps = sample_count(params) + int(extra_step)
    total = 0
    if kind in ("snapshots", "both"):
        dims = (size,) * 3 if isinstance(size, int) else size
        nodes = math.prod(params["order"] * n + 1 for n in dims)
        total += snapshot_storage_bytes(nodes, len(range(0, steps, interval)))
    if kind in ("sismograms", "both"):
        total += 8 + 4 * steps * (count_receivers(Path(config["receivers"])) + 1)
    return total


def estimate(config_path, cases, data):
    """TP1 writes both outputs together. TP2 also runs precision trials at S/M/L."""
    tp1 = config_path.name == "config.json"
    config = load_config(config_path, None if tp1 else "compare", check_executable=False)
    params = config["parameters"]
    steps = sample_count(params)
    cadence = params["snap-time-interval"]
    repetitions = config["repetitions"]
    receivers = count_receivers(Path(config["receivers"])) if "sismograms" in data else 0
    rows = []
    for case, size in get_sizes(config, cases):
        nodes = (params["order"] * size + 1) ** 3
        intervals = []
        if "snapshots" in data:
            intervals = [cadence] * repetitions
            if not tp1 and case in CASES:
                intervals.extend(k for k in config["precision_intervals"] if k != cadence)
        snapshots = sum(len(range(0, steps, k)) for k in intervals)
        mesh_bytes = 12 * nodes * len(intervals)
        signal = 8 + 4 * steps * (receivers + 1) if receivers else 0
        largest = snapshot_storage_bytes(nodes, len(range(0, steps, min(intervals)))) if intervals else 0
        rows.append({
            "case": case, "size": size, "nodes": nodes,
            "snapshot_bytes": 4 * nodes, "snapshot_count": snapshots,
            "mesh_bytes": mesh_bytes, "snapshots_bytes": mesh_bytes + 4 * nodes * snapshots,
            "sismograms_bytes": repetitions * signal,
            "peak_bytes": largest + signal if tp1 else max(largest, signal),
        })
    return steps, receivers, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--cases", nargs="+", choices=("S", "M", "L"), help="Limiter aux tailles de référence")
    parser.add_argument("--data", nargs="+", choices=("snapshots", "sismograms"),
                        default=["snapshots", "sismograms"])
    args = parser.parse_args()
    try:
        if (args.cases and len(set(args.cases)) != len(args.cases)) or len(set(args.data)) != len(args.data):
            raise ValueError("Cas ou types répétés")
        steps, receivers, rows = estimate(args.config.resolve(), args.cases, args.data)
        print(f"Pas physiques estimés : {steps} ; récepteurs : {receivers}")
        print("Cas     N       Nœuds    MB/snapshot  Fichiers snapshot  Champs GB  Maillages GB  Sismos GB    Total GB")
        total = 0
        for row in rows:
            size_bytes = row["snapshots_bytes"] + row["sismograms_bytes"]
            total += size_bytes
            print(f"{row['case']:3} {row['size']:5} {row['nodes']:11} "
                  f"{row['snapshot_bytes']/1e6:14.5f} {row['snapshot_count']:18} "
                  f"{row['snapshot_bytes']*row['snapshot_count']/1e9:10.5f} "
                  f"{row['mesh_bytes']/1e9:12.5f} {row['sismograms_bytes']/1e9:10.6f} "
                  f"{size_bytes/1e9:11.5f}")
        print(f"TOTAL BRUT : {total / 1e9:.5f} GB = {total / 2**30:.5f} GiB")
        print(f"Pic brut temporaire estimé : {max(row['peak_bytes'] for row in rows) / 1e9:.5f} GB")
        print("GB = 1 000 000 000 octets ; GiB = 1 073 741 824 octets.")
        print("Un mesh.bin par essai ad-hoc avec snapshots ; les références in-situ n'en écrivent pas.")
        print("Nombre de pas estimé avec la division float32 du solveur. "
              "Le nombre mesuré est dans metrics.json (simulation.sample_count).")
        print("Hors JSON de statistiques, métriques, logs, figures, rapports, "
              "espace de gestion du système de fichiers et résultats déjà présents.")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
