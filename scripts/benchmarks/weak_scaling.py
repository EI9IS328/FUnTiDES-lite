#!/usr/bin/env python3
"""Measure OpenMP weak scaling with a constant number of elements per thread."""

import argparse
import math
from pathlib import Path
import subprocess
import sys

from common import checkpoint_csv, cpu_resources, environment, finish_campaign, load_config
from strong_scaling import (LIBRARY_THREADS, check_runtime, plot_scaling, process_environment,
                            run_trials, scaling_summary)


AXES = ("ex", "ey", "ez")
LENGTHS = ("lx", "ly", "lz")


def case_config(config, case):
    """Grow physical lengths with the mesh to preserve each element's dimensions."""
    base = config["cases"][0]
    lengths = {length: config["parameters"][length] * case[axis] / base[axis]
               for length, axis in zip(LENGTHS, AXES)}
    return {**config, "size": tuple(case[axis] for axis in AXES),
            "parameters": {**config["parameters"], **lengths}}


def node_count(config, case):
    return math.prod(config["parameters"]["order"] * case[axis] + 1 for axis in AXES)


def plot_results(summary, output, config, plt):
    threads = [case["threads"] for case in config["cases"]]
    elements = math.prod(config["cases"][0][axis] for axis in AXES)
    plot_scaling(summary, output, config, plt, threads, f"{elements} éléments/thread", weak=True)


def scaling_cases(config):
    cases = []
    for case in config["cases"]:
        current = case_config(config, case)
        elements = math.prod(current["size"])
        nodes = node_count(config, case)
        cases.append({**case, **{key: current["parameters"][key] for key in LENGTHS},
                      "element_count": elements, "elements_per_thread": elements // case["threads"],
                      "node_count": nodes, "nodes_per_thread": nodes / case["threads"]})
    return cases


def run_campaign(config, info, plt, resume=False):
    configurations = {case["threads"]: case_config(config, case) for case in config["cases"]}
    output, work, records = run_trials(config, info, scaling_cases(config), configurations, resume)
    summary = scaling_summary(records, weak=True)
    checkpoint_csv(output / "summary.csv", summary)
    figures = output / "figures"
    plot_results(summary, figures, config, plt)
    finish_campaign(output, work, len(records))
    print(f"Campagne terminée : {output}\nFigures : {figures}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true", help="Reprendre la campagne de run_all.sh")
    args = parser.parse_args()
    try:
        config_path = args.config.resolve()
        config = load_config(config_path, "weak")
        threads = [case["threads"] for case in config["cases"]]
        resources = cpu_resources()
        limit = resources["physical_cores"] or len(resources["affinity_cpus"])
        if max(threads) > limit:
            raise ValueError(f"threads dépasse les {limit} cœurs disponibles détectés ; adapter la configuration")
        if resources["physical_cores"] is None:
            print("Topologie physique inconnue : vérifier les cœurs disponibles avant d'interpréter les résultats.")
        info = environment(config, Path(config["storage"]["directory"]))
        if info["build"].get("CMAKE_BUILD_TYPE") != "Release":
            raise ValueError("Compilation Release non confirmée dans CMakeCache.txt ; configurer votre build en Release")
        for p in threads:
            probe = subprocess.run([config["executable"], f"--kokkos-num-threads={p}", "--help"],
                                   env=process_environment(p), capture_output=True, text=True, check=True)
            check_runtime(probe.stdout, p)
            if "--outputs" not in probe.stdout:
                raise ValueError("Recompiler semproxy : --outputs est absent")
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        def recorded_settings(p):
            return {key: value for key, value in process_environment(p).items()
                    if key.startswith(("OMP_", "KOKKOS_")) or key in LIBRARY_THREADS}
        info.update(resources)
        info.update(executable=config["executable"], python=sys.version, numpy=np.__version__,
                    matplotlib=matplotlib.__version__, OMP_NUM_THREADS=threads,
                    simulation_environment={str(p): recorded_settings(p) for p in threads},
                    analysis_environment=recorded_settings(1))
        run_campaign(config, info, plt, args.resume)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, ImportError,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
