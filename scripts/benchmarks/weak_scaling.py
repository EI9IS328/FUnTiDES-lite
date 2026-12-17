#!/usr/bin/env python3
"""Measure OpenMP weak scaling with a constant number of elements per thread."""

import math

from strong_scaling import main, plot_scaling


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


def prepare(config):
    configurations = {case["threads"]: case_config(config, case) for case in config["cases"]}
    return scaling_cases(config), configurations


if __name__ == "__main__":
    main("weak", prepare)
