#!/usr/bin/env python3
"""Cumulative binary writes and peak work space for the four TP2 campaigns."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from common import RESERVE_BYTES, load_config
from estimate_storage import estimate, raw_run_bytes


def estimate_all(folder):
    _, _, sizes = estimate(folder / "compare_config.json", None, ["snapshots", "sismograms"])
    rows = [{"config": "compare_config.json",
             "snapshots_bytes": sum(row["snapshots_bytes"] for row in sizes),
             "sismograms_bytes": sum(row["sismograms_bytes"] for row in sizes),
             "peak_bytes": max(row["peak_bytes"] for row in sizes)}]
    for mode in ("strong", "weak"):
        name = f"{mode}_scaling_config.json"
        config = load_config(folder / name, mode, check_executable=False)
        if config.get("protocol") == "compute":
            rows.append({"config": name, "snapshots_bytes": 0,
                         "sismograms_bytes": 0, "peak_bytes": 0})
            continue
        if mode == "strong":
            sizes = [config["size"]] * len(config["threads"])
        else:
            sizes = [(c["ex"], c["ey"], c["ez"]) for c in config["cases"]]
        k = config["parameters"]["snap-time-interval"]
        fields = [raw_run_bytes(config, size, "snapshots", k) for size in sizes]
        signal = raw_run_bytes(config, sizes[0], "sismograms", k)
        rows.append({"config": name, "snapshots_bytes": sum(fields) * config["repetitions"],
                     "sismograms_bytes": signal * len(sizes) * config["repetitions"],
                     "peak_bytes": max(max(fields), signal)})
    rows.append({"config": "config.json (CPU/GPU)", "snapshots_bytes": 0,
                 "sismograms_bytes": 0, "peak_bytes": 0})
    return rows


def main():
    try:
        if len(sys.argv) != 1:
            raise ValueError("Ce script s'utilise sans argument")
        rows = estimate_all(Path(__file__).resolve().parent)
        print("Volumes écrits cumulés et pic brut temporaire avec nettoyage après chaque essai")
        print(f"{'Configuration':31} {'Snapshots (GB)':>15} {'Sismos (GB)':>14} "
              f"{'Écrit total (GB)':>17} {'Pic brut (GB)':>15}")
        snapshots = signals = 0
        for row in rows:
            snapshots += row["snapshots_bytes"]
            signals += row["sismograms_bytes"]
            total = row["snapshots_bytes"] + row["sismograms_bytes"]
            print(f"{row['config']:31} {row['snapshots_bytes']/1e9:15.5f} "
                  f"{row['sismograms_bytes']/1e9:14.5f} {total/1e9:17.5f} "
                  f"{row['peak_bytes']/1e9:15.5f}")
        print(f"{'TOTAL TP2':31} {snapshots/1e9:15.5f} "
              f"{signals/1e9:14.5f} {(snapshots+signals)/1e9:17.5f}")
        print("GB = 1 000 000 000 octets. Toutes les répétitions sont incluses.")
        print("Chaque essai ad-hoc avec snapshots écrit mesh.bin une fois, puis les pressions float32.")
        print("La précision temporelle utilise les statistiques in-situ à chaque pas, sans binaire supplémentaire.")
        peak = max(row["peak_bytes"] for row in rows)
        print(f"PIC BRUT GLOBAL : {peak/1e9:.5f} GB (maximum, pas somme des pics).")
        config = load_config(Path(__file__).with_name("config.json"), check_executable=False)
        storage = config["storage"]
        print(f"Stockage de travail {storage['directory']} avec un budget de {storage['budget_gb']} GB.")
        print("Pic hors rendus SVG, mesures et journaux. Réserve de 1 GB et contrôle avant chaque essai.")
        if peak + RESERVE_BYTES > storage["budget_gb"] * 1e9:
            print("ATTENTION : pic supérieur au budget. La campagne complète sera refusée avant le lancement.")
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        sys.exit(f"Erreur : {error}")


if __name__ == "__main__":
    main()
