#!/usr/bin/env python3
"""Check timing overhead, post-snapshot solver times and sampled GPU memory.

Run on the report machine with the same Release executable and work filesystem
as the benchmarks. Sampling GPU memory is a separate, untimed experiment.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter

from common import checkpoint_csv, environment, finish_trial, load_config, probe, run_command
from common import start_campaign, summarize
from compare import command
from estimate_storage import raw_run_bytes, sample_count


GPU_STUDIES = ("uvm", "vram")


def snapshot_command(config, size, *, snapshots, fsync=False):
    interval = config["parameters"]["snap-time-interval"]
    args = command(config, size, "snapshots", "ad-hoc", interval, config["receivers"])
    if not snapshots:
        args = args[:-3]  # Omit --is-snapshots and --snap-folder snapshots.
    args.append("--quiet-steps")
    if fsync:
        args.append("--fsync-outputs")
    return args


def validate_run(directory, config, size, backend, snapshots, phase_timers):
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    metrics = report["simulation"]
    params = config["parameters"]
    count = sample_count(params)
    expected_steps = range(0, count, params["snap-time-interval"]) if snapshots else ()
    if (metrics["execution_space"] != backend or metrics["sample_count"] != count
            or metrics["element_count"] != size**3 or metrics["node_count"] != (params["order"] * size + 1)**3
            or metrics["outputs"] != "snapshots" or report["in_situ"] is not None
            or metrics["receiver_count"] != 0 or metrics["snapshot_count"] != len(expected_steps)
            or metrics["phase_timers"] is not phase_timers):
        raise ValueError(f"Mesures incompatibles avec la configuration dans {directory}")

    files = {"mesh.bin", *(f"snapshot_{step}.bin" for step in expected_steps)} if snapshots else set()
    actual = {p.name: p.stat().st_size for p in (directory / "snapshots").glob("*.bin")}
    if set(actual) != files or any(
        length != metrics["node_count"] * (12 if name == "mesh.bin" else 4)
        for name, length in actual.items()
    ):
        raise ValueError(f"Fichiers de champ inattendus dans {directory}")
    return report


def snapshot_hashes(directory):
    hashes = {}
    for path in (directory / "snapshots").glob("*.bin"):
        with path.open("rb") as source:
            hashes[path.name] = hashlib.file_digest(source, "sha256").hexdigest()
    return hashes


def overhead(config, output, work, backend, repetitions, fsync):
    size = config["sizes"]["M"]
    args = snapshot_command(config, size, snapshots=True, fsync=fsync)
    runs, pairs = [], []
    for repeat in range(1, repetitions + 1):
        times, checksums = {}, {}
        order = (False, True) if repeat % 2 else (True, False)
        for enabled in order:
            folder = work / f"overhead-{repeat:02d}-{'on' if enabled else 'off'}"
            folder.mkdir()
            invocation = args if enabled else [*args, "--no-phase-timers"]
            start = perf_counter()
            run_command(invocation, folder, "simulation")
            elapsed = perf_counter() - start
            metrics = validate_run(folder, config, size, backend, True, enabled)["simulation"]
            if metrics["fsync_outputs"] is not fsync:
                raise ValueError("Politique fsync inattendue")
            times[enabled] = elapsed
            checksums[enabled] = snapshot_hashes(folder)
            finish_trial(folder, output)
            runs.append({"repeat": repeat, "size": size, "phase_timers": enabled,
                         "fsync_outputs": fsync, "wall_seconds": elapsed})
            checkpoint_csv(output / "overhead_runs.csv", runs)
        # Parallel atomic assembly can change floating-point rounding between runs.
        if checksums[False]["mesh.bin"] != checksums[True]["mesh.bin"]:
            raise ValueError("Le maillage diffère avec et sans chronomètres")
        pairs.append({"repeat": repeat, "without_timers_seconds": times[False],
                      "with_timers_seconds": times[True],
                      "overhead_percent": 100 * (times[True] / times[False] - 1),
                      "identical_snapshot_files": sum(checksums[False][name] == digest
                                                      for name, digest in checksums[True].items()
                                                      if name != "mesh.bin")})
        checkpoint_csv(output / "overhead_pairs.csv", pairs)
        print(f"Instrumentation M, paire {repeat}/{repetitions}", flush=True)
    stats = summarize(row["overhead_percent"] for row in pairs)
    return [{"case": "M", "size": size, "metric": "overhead_percent", **stats}]


def uvm(config, output, work, backend, repetitions, fsync):
    size = config["sizes"]["M"]
    params = config["parameters"]
    # Omit the first output: creation of mesh.bin makes it a distinct event.
    steps = range(params["snap-time-interval"] + 1, sample_count(params), params["snap-time-interval"])
    if not steps:
        raise ValueError("La mesure UVM demande au moins deux snapshots dont le pas suivant existe")
    rows, pairs = [], []
    for repeat in range(1, repetitions + 1):
        times = {}
        order = (False, True) if repeat % 2 else (True, False)
        for enabled in order:
            folder = work / f"uvm-{repeat:02d}-{'snapshot' if enabled else 'control'}"
            folder.mkdir()
            args = snapshot_command(config, size, snapshots=enabled, fsync=fsync)
            run_command([*args, "--trace-solver-steps"], folder, "simulation")
            report = validate_run(folder, config, size, backend, enabled, True)
            trace = report["solver_step_seconds"]
            if len(trace) != sample_count(params) or any(t <= 0 or not math.isfinite(t) for t in trace):
                raise ValueError(f"Trace du solveur incomplète dans {folder}")
            times[enabled] = trace
            finish_trial(folder, output)

        differences = []
        for step in steps:
            reference, after_snapshot = times[False][step], times[True][step]
            diff = (after_snapshot - reference) * 1e3
            rows.append({"repeat": repeat, "snapshot_step": step - 1, "measured_step": step,
                         "control_ms": reference * 1e3, "after_snapshot_ms": after_snapshot * 1e3,
                         "difference_ms": diff})
            differences.append(diff)
        pairs.append({"repeat": repeat, "paired_steps": len(steps),
                      "median_difference_ms": summarize(differences)["median"]})
        checkpoint_csv(output / "uvm_steps.csv", rows)
        checkpoint_csv(output / "uvm_pairs.csv", pairs)
        print(f"UVM M, paire {repeat}/{repetitions}", flush=True)
    stats = summarize(row["median_difference_ms"] for row in pairs)
    return [{"case": "M", "size": size, "metric": "post_snapshot_difference_ms", **stats}]


def gpu_devices():
    rows = probe("nvidia-smi", "--query-gpu=uuid,name,memory.total",
                 "--format=csv,noheader,nounits")
    devices = {}
    for fields in csv.reader((rows or "").splitlines()):
        if len(fields) == 3:
            uuid, name, memory = (field.strip() for field in fields)
            devices[uuid] = (name, memory)
    return devices


def sample_memory(pid):
    """Use process memory, excluding all other GPU clients."""
    rows = probe("nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                 "--format=csv,noheader,nounits")
    memory = {}
    for fields in csv.reader((rows or "").splitlines()):
        if len(fields) != 3:
            continue
        process, uuid, used = fields
        if process.strip() == str(pid) and used.strip().isdecimal():
            device = uuid.strip()
            memory[device] = memory.get(device, 0) + int(used)
    return memory


def vram(config, output, work, backend, interval):
    devices = gpu_devices()
    rows = []
    for case in ("S", "M", "L"):
        size = config["sizes"][case]
        folder = work / f"vram-{case}"
        folder.mkdir()
        args = snapshot_command(config, size, snapshots=False)
        peaks = {}
        sample_starts = []
        with (folder / "simulation.log").open("w", encoding="utf-8") as log:
            print(" ".join(args), file=log, flush=True)
            with subprocess.Popen(args, cwd=folder, stdout=log, stderr=subprocess.STDOUT) as process:
                try:
                    while process.poll() is None:
                        started = perf_counter()
                        sample_starts.append(started)
                        for uuid, mib in sample_memory(process.pid).items():
                            peak, matches = peaks.get(uuid, (0, 0))
                            peaks[uuid] = max(peak, mib), matches + 1
                        try:
                            process.wait(timeout=max(0, interval - (perf_counter() - started)))
                        except subprocess.TimeoutExpired:
                            continue
                except BaseException:
                    if process.poll() is None:
                        process.terminate()
                    raise
                if process.returncode:
                    raise RuntimeError(f"Simulation interrompue, voir {folder / 'simulation.log'}")
        validate_run(folder, config, size, backend, False, True)
        gaps = [b - a for a, b in zip(sample_starts, sample_starts[1:])]
        for uuid, (peak, matches) in (peaks or {None: (None, 0)}).items():
            gpu, total = devices.get(uuid, (None, None))
            rows.append({"case": case, "size": size, "gpu_uuid": uuid, "gpu": gpu,
                         "gpu_total_mib": total, "observed_peak_mib": peak,
                         "target_interval_seconds": interval, "polls": len(sample_starts),
                         "median_poll_gap_seconds": summarize(gaps)["median"] if gaps else None,
                         "samples": matches})
        finish_trial(folder, output)
        checkpoint_csv(output / "vram.csv", rows)
        print(f"VRAM {case}, {sum(count for _, count in peaks.values())} relevés valides", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--study", choices=("all", "overhead", *GPU_STUDIES), default="all")
    parser.add_argument("--repetitions", type=int, default=5, help="Nombre de paires par étude de temps, minimum 5")
    parser.add_argument("--vram-interval", type=float, default=.2, help="Intervalle cible entre relevés VRAM, en secondes")
    parser.add_argument("--fsync-outputs", action="store_true", help="Synchroniser les sorties de champ des essais")
    args = parser.parse_args()
    if args.repetitions < 5 or not math.isfinite(args.vram_interval) or args.vram_interval <= 0:
        parser.error("Au moins cinq répétitions et un intervalle VRAM strictement positif sont requis")
    try:
        config = load_config(args.config)
        studies = ("overhead", *GPU_STUDIES) if args.study == "all" else (args.study,)
        m = config["sizes"]["M"]
        cadence = config["parameters"]["snap-time-interval"]
        peak = 0 if studies == ("vram",) else raw_run_bytes(config, m, "snapshots", cadence, extra_step=True)
        help_text = probe(config["executable"], "--help") or ""
        if any(f"--{flag}" not in help_text for flag in ("quiet-steps", "no-phase-timers", "trace-solver-steps")):
            raise ValueError("Recompiler semproxy pour les mesures du protocole")
        info = environment(config, Path(config["storage"]["directory"]))
        backend = info["execution_space"]
        if info["build"].get("CMAKE_BUILD_TYPE") != "Release":
            raise ValueError("Utiliser un build Release")
        if backend != "Cuda" and any(study in GPU_STUDIES for study in studies):
            raise ValueError("Les études UVM et VRAM demandent Kokkos/CUDA. Sur CPU, utiliser --study overhead.")
        if "uvm" in studies and sample_count(config["parameters"]) <= cadence + 1:
            raise ValueError("Pour UVM, augmenter timemax pour mesurer le pas qui suit le deuxième snapshot")
        info["cache_policy"] = ("Sorties de champ synchronisées par fsync." if args.fsync_outputs
                                else "Écritures jusqu'à close() sans fsync.")
        output, work = start_campaign("benchmark-protocol", config, peak, info)
        settings = {"studies": studies, "repetitions": args.repetitions,
                    "fsync_outputs": args.fsync_outputs, "vram_interval_seconds": args.vram_interval,
                    "vram_repetitions": 1, "filesystem": probe("df", "-T", str(work))}
        (output / "protocol.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        summary = []
        for study in studies:
            if study == "overhead":
                summary.extend(overhead(config, output, work, backend, args.repetitions, args.fsync_outputs))
            elif study == "uvm":
                summary.extend(uvm(config, output, work, backend, args.repetitions, args.fsync_outputs))
            else:
                vram(config, output, work, backend, args.vram_interval)
            if summary:
                checkpoint_csv(output / "summary.csv", summary)
        work.rmdir()
        print(f"Mesures disponibles dans {output}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
