import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROXY_TIME_PATTERNS = {
    "kernel_seconds": r"Elapsed Kernel Time\s*:\s*([\d.eE+-]+)\s+seconds",
    "output_seconds": r"Elapsed Output Time\s*:\s*([\d.eE+-]+)\s+seconds",
    "proxy_total_seconds": r"Elapsed TotalExe Time\s*:\s*([\d.eE+-]+)\s+seconds",
    "snapshot_host_copy_seconds": r"Snapshot Host Copy Time\s*:\s*([\d.eE+-]+)\s+seconds",
    "snapshot_file_write_seconds": r"Snapshot File Write Time\s*:\s*([\d.eE+-]+)\s+seconds",
    "in_situ_analysis_seconds": r"In Situ Statistics Compute Time\s*:\s*([\d.eE+-]+)\s+seconds",
    "in_situ_host_copy_seconds": r"In Situ Statistics Host Copy Time\s*:\s*([\d.eE+-]+)\s+seconds",
    "in_situ_statistics_write_seconds": r"In Situ Statistics File Write Time\s*:\s*([\d.eE+-]+)\s+seconds",
    "snapshot_bytes": r"Snapshot Bytes\s*:\s*([\d.eE+-]+)",
    "in_situ_bytes": r"In Situ Bytes\s*:\s*([\d.eE+-]+)",
    "slice_bytes_total": r"Slice Bytes Total\s*:\s*([\d.eE+-]+)",
}
AD_HOC_TIME_PATTERNS = {
    "ad_hoc_snapshot_read_seconds": r"Ad-hoc Snapshot Read Time:\s*([\d.eE+-]+)\s+seconds",
    "ad_hoc_analysis_seconds": r"Ad-hoc Analysis Time:\s*([\d.eE+-]+)\s+seconds",
    "ad_hoc_statistics_write_seconds": r"Ad-hoc Statistics Write Time:\s*([\d.eE+-]+)\s+seconds",
    "ad_hoc_plot_seconds": r"Ad-hoc Plot Time:\s*([\d.eE+-]+)\s+seconds",
}

# Colonnes exactes demandées par le TP
FIELDS = [
    "ex", "mode",
    "tps_analyse_pur",
    "tps_workflow_adhoc",
    "tps_workflow_insitu",
    "tps_total",
    "tps_ecriture_disque",
    "vol_donnees_brutes_MB",
    "vol_res_insitu_MB",
    "vol_economise_slices_MB",
    "ecart_valeur_max",
    "theorique_vol_snapshot_MB",
    "theorique_nb_pas_tps",
    "theorique_cout_calcul",
    "theorique_vol_total_ecrit_MB"
]

def parse_times(output, patterns):
    values = {}
    for field, pattern in patterns.items():
        match = re.search(pattern, output)
        if match is None:
            values[field] = 0.0  # Tolérance aux erreurs : 0.0 si non trouvé
        else:
            values[field] = float(match.group(1))
    return values

def print_progress(message):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)

def run_proxy(command, work_dir):
    start = time.perf_counter()
    result = subprocess.run(
        command, cwd=work_dir, text=True, capture_output=True, check=False
    )
    elapsed = time.perf_counter() - start
    if result.returncode:
        output = result.stdout + result.stderr
        raise RuntimeError(
            f"semproxy failed with exit code {result.returncode}:\n"
            + "\n".join(output.splitlines()[-40:])
        )
    return parse_times(result.stdout, PROXY_TIME_PATTERNS), elapsed

def run_case(args, semproxy, statistics_script, ex, repetition, mode):
    with tempfile.TemporaryDirectory(prefix=f"semproxy_{mode}_ex{ex}_") as temp:
        work_dir = Path(temp)
        snapshot_dir = work_dir / "snapshots"
        snapshots_enabled = (mode in ("ad-hoc", "both"))
        stats_enabled = (mode in ("in_situ", "both"))
        
        command = [
            str(semproxy),
            "--ex", str(ex), "--ey", str(ex), "--ez", str(ex),
            "--timemax", str(args.timemax),
            "--snap-interval", str(args.snap_interval),
            f"--snapshots={str(snapshots_enabled).lower()}",
            f"--stats={str(stats_enabled).lower()}",
        ]
        if snapshots_enabled:
            command.append(f"--snap-folder={snapshot_dir}")

        print_progress("Starting semproxy...")
        proxy_times, proxy_wall = run_proxy(command, work_dir)
        print_progress(f"semproxy finished ({proxy_wall:.1f} s).")
        stats_wall = 0.0
        ad_hoc_times = {field: 0.0 for field in AD_HOC_TIME_PATTERNS}

        # AD-HOC Analysis
        if snapshots_enabled:
            print_progress("Starting ad-hoc snapshot analysis...")
            env = os.environ.copy()
            env["MPLBACKEND"] = "Agg"
            start = time.perf_counter()
            result = subprocess.run(
                [sys.executable, str(statistics_script), "--snapshot-dir", str(snapshot_dir), "--no-show"],
                cwd=work_dir, env=env, text=True, capture_output=True, check=False,
            )
            stats_wall = time.perf_counter() - start
            if result.returncode == 0:
                ad_hoc_times = parse_times(result.stdout, AD_HOC_TIME_PATTERNS)
                print_progress(f"Ad-hoc analysis finished ({stats_wall:.1f} s).")
            else:
                output = result.stdout + result.stderr
                print_progress(
                    f"ERROR: ad-hoc analysis exited with code "
                    f"{result.returncode} ({stats_wall:.1f} s)."
                )
                if output.strip():
                    print("\n".join(output.splitlines()[-20:]), flush=True)

        # -- Calcul des Ecarts de Précision (Ecart de valeur) --
        ecart_valeur = 0.0
        if mode == "both":
            print_progress("Calculating the precision difference...")
            try:
                insitu_file = work_dir / "pnMaxs_field.bin"
                if insitu_file.exists():
                    insitu_max = np.fromfile(insitu_file, dtype=np.float32)
                    adhoc_max = np.full_like(insitu_max, -np.inf)
                    for f in snapshot_dir.glob("snapshot_*.bin"):
                        snap_data = np.fromfile(f, dtype=np.float32)
                        adhoc_max = np.maximum(adhoc_max, snap_data)
                    ecart_valeur = float(np.abs(insitu_max - adhoc_max).max())
            except Exception as e:
                print(f"Error calculating the precision difference: {e}")
            print_progress(
                f"Precision difference calculated ({ecart_valeur:.3e})."
            )

        # -- Mapping des Temps --
        tps_analyse_pur = proxy_times["in_situ_analysis_seconds"] + ad_hoc_times.get("ad_hoc_analysis_seconds", 0.0)
        tps_workflow_adhoc = proxy_times["snapshot_host_copy_seconds"] + proxy_times["snapshot_file_write_seconds"] + stats_wall
        tps_workflow_insitu = proxy_times["in_situ_host_copy_seconds"] + proxy_times["in_situ_statistics_write_seconds"] + proxy_times["in_situ_analysis_seconds"]
        tps_total = proxy_wall + stats_wall
        tps_ecriture_disque = proxy_times["snapshot_file_write_seconds"] + proxy_times["in_situ_statistics_write_seconds"] + ad_hoc_times.get("ad_hoc_statistics_write_seconds", 0.0)
        
        # -- Mapping des Volumes --
        vol_donnees_brutes_MB = proxy_times["snapshot_bytes"] / 1e6
        vol_res_insitu_MB = proxy_times["in_situ_bytes"] / 1e6
        vol_economise_slices_MB = max(0.0, (proxy_times["snapshot_bytes"] - proxy_times["slice_bytes_total"]) / 1e6)

        # -- Modèle de Scalabilité Théorique --
        order = 2  # Ordre par défaut
        nodes_1d = (ex * order) + 1
        nodes_3d = nodes_1d ** 3
        
        theorique_vol_snapshot_MB = (nodes_3d * 4) / 1e6 # 4 bytes per float
        dt = 0.05 / ex # Règle de stabilité CFL : dt ~ 1/N
        theorique_nb_pas_tps = args.timemax / dt
        theorique_cout_calcul = (ex ** 4) # O(N^4) total complexity
        
        num_outputs = theorique_nb_pas_tps / args.snap_interval
        theorique_vol_total_ecrit_MB = theorique_vol_snapshot_MB * num_outputs

        return {
            "ex": ex,
            "mode": mode,
            "tps_analyse_pur": tps_analyse_pur,
            "tps_workflow_adhoc": tps_workflow_adhoc,
            "tps_workflow_insitu": tps_workflow_insitu,
            "tps_total": tps_total,
            "tps_ecriture_disque": tps_ecriture_disque,
            "vol_donnees_brutes_MB": vol_donnees_brutes_MB,
            "vol_res_insitu_MB": vol_res_insitu_MB,
            "vol_economise_slices_MB": vol_economise_slices_MB,
            "ecart_valeur_max": ecart_valeur,
            "theorique_vol_snapshot_MB": theorique_vol_snapshot_MB,
            "theorique_nb_pas_tps": theorique_nb_pas_tps,
            "theorique_cout_calcul": theorique_cout_calcul,
            "theorique_vol_total_ecrit_MB": theorique_vol_total_ecrit_MB
        }

def main():
    parser = argparse.ArgumentParser(description="Compare in-situ and ad-hoc SEM statistics.")
    parser.add_argument("--ex", type=int, nargs="+", default=[50])
    parser.add_argument("--timemax", type=float, default=1.5)
    parser.add_argument("--snap-interval", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--semproxy", type=Path, default=ROOT / "build/bin/semproxy")
    parser.add_argument("--statistics-script", type=Path, default=ROOT / "visu/descriptive_statistics.py")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    semproxy = args.semproxy.resolve()
    statistics_script = args.statistics_script.resolve()
    
    output = args.output
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = ROOT / "bench" / f"stats_benchmark_{stamp}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    # Ajout du mode "both" pour pouvoir calculer l'écart de précision
    modes = ("no_stats", "in_situ", "ad-hoc", "both")
    total_cases = args.repetitions * len(args.ex) * len(modes)
    benchmark_start = time.perf_counter()
    case_number = 0

    with output.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
        writer.writeheader()
        for repetition in range(1, args.repetitions + 1):
            for ex in args.ex:
                for mode in modes:
                    case_number += 1
                    print_progress(
                        f"[{case_number}/{total_cases}] Starting case "
                        f"repetition={repetition}/{args.repetitions}, "
                        f"ex={ex}, mode={mode}."
                    )
                    row = run_case(args, semproxy, statistics_script, ex, repetition, mode)
                    writer.writerow(row)
                    csv_file.flush()
                    elapsed = time.perf_counter() - benchmark_start
                    remaining_cases = total_cases - case_number
                    eta = elapsed / case_number * remaining_cases
                    print_progress(
                        f"[{case_number}/{total_cases}] Case finished: "
                        f"ex={ex}, mode={mode}, "
                        f"temps_total={row['tps_total']:.3f} s, "
                        f"precision_difference={row['ecart_valeur_max']:.3e}. "
                        f"Elapsed={elapsed:.1f} s, estimated remaining={eta:.1f} s."
                    )
    print_progress(f"Benchmark finished. CSV written to {output}")

if __name__ == "__main__":
    main()