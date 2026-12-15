#!/usr/bin/env python3
"""TP3 RLE study: compression ratio of raw / quantized data, traversal orders
and difference encoding, on snapshots and sismograms.

Input: the output folder of ONE ad-hoc run with raw snapshots, e.g.
    ./bin/semproxy --ex 20 --ey 20 --ez 20 --timemax 1.0 --snap-time-interval 50 \
                   --recepteur ../receivers.txt --is-snapshots --snap-folder snaps
which writes snaps/mesh.bin, snaps/snapshot_<step>.bin and sismos.bin.

Quantization uses the same formula as SEMproxy::writeQuantizedSnapshot
(per-snapshot min/max, code = lround((p - min) / (max - min) * (2^bits - 1))),
and sizes follow the C++ file formats, so the "q8"/"q16" columns match the
size of the .qbin files written with --quantize-bits N --rle.

Ratio = original float32 bytes / encoded bytes (headers included).

Usage (from the run folder):
    python3 <repo>/scripts/benchmarks/rle_explore.py [snaps] [--sismos sismos.bin]
Outputs: rle_explore_snapshots.csv, rle_explore_sismograms.csv, rle_explore.png
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np

QBIN_HEADER = 1 + 1 + 4 + 4  # bits, encoding, min, max (see writeQuantizedSnapshot)
RUN_COUNT = 8                # uint64 written by rleWrite


def count_runs(values):
    """Number of RLE runs, comparing values byte by byte (like sameBits)."""
    if values.size == 0:
        return 0
    as_bytes = np.ascontiguousarray(values).view(np.uint8).reshape(values.size, -1)
    return 1 + int(np.count_nonzero(np.any(as_bytes[1:] != as_bytes[:-1], axis=1)))


def rle_bytes(values, header=0):
    """Size written by rleWrite (+ optional file header)."""
    return header + RUN_COUNT + count_runs(values) * (values.itemsize + 4)


def ratio(n_values, encoded_bytes):
    return n_values * 4 / encoded_bytes


def quantize(field, bits):
    """Same formula as the C++ quantizer (double arithmetic, lround)."""
    lo = np.float32(field.min())
    hi = np.float32(field.max())
    dtype = np.uint8 if bits == 8 else np.uint16
    rng = float(hi) - float(lo)
    if rng <= 0:
        return np.zeros(field.size, dtype=dtype)
    fraction = (field.astype(np.float64) - float(lo)) / rng
    return np.floor(fraction * (2**bits - 1) + 0.5).astype(dtype)  # lround, x >= 0


def block_order(n, block):
    """Permutation visiting an n^3 node grid block by block."""
    k, j, i = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    nb = (n + block - 1) // block
    block_id = ((k // block) * nb + (j // block)) * nb + (i // block)
    inside = ((k % block) * block + (j % block)) * block + (i % block)
    return np.argsort((block_id * block**3 + inside).ravel(), kind="stable")


def step_of(path):
    return int(re.findall(r"\d+", path.stem)[0])


def study_snapshots(folder):
    n_nodes = (folder / "mesh.bin").stat().st_size // 12
    files = sorted(folder.glob("snapshot_*.bin"), key=step_of)
    if not files:
        raise SystemExit(f"No raw snapshot_*.bin in {folder} (run with --is-snapshots)")
    n = round(n_nodes ** (1 / 3))
    cubic = n**3 == n_nodes  # orders need ex = ey = ez
    if cubic:
        # Code numbering: node = i + j*nx + k*nx*ny (x fastest).
        z_first = np.arange(n_nodes).reshape(n, n, n).transpose(2, 1, 0).ravel()
        blocks = block_order(n, 8)

    columns = ["timestep", "raw_rle", "q16_raw", "q16_rle", "q8_raw", "q8_rle",
               "q8_rle_z_first", "q8_rle_blocks8",
               "q8_diff_space_rle", "q8_diff_time_rle"]
    rows, previous = [], None
    for path in files:
        p = np.fromfile(path, dtype=np.float32)
        q8, q16 = quantize(p, 8), quantize(p, 16)
        c8 = q8.astype(np.int16)  # differences need 9 bits -> int16
        prev8 = (quantize(previous, 8).astype(np.int16) if previous is not None
                 else np.zeros_like(c8))
        row = [step_of(path),
               ratio(n_nodes, rle_bytes(p)),
               ratio(n_nodes, QBIN_HEADER + 2 * n_nodes),
               ratio(n_nodes, rle_bytes(q16, QBIN_HEADER)),
               ratio(n_nodes, QBIN_HEADER + n_nodes),
               ratio(n_nodes, rle_bytes(q8, QBIN_HEADER)),
               ratio(n_nodes, rle_bytes(q8[z_first], QBIN_HEADER)) if cubic else float("nan"),
               ratio(n_nodes, rle_bytes(q8[blocks], QBIN_HEADER)) if cubic else float("nan"),
               ratio(n_nodes, rle_bytes(np.diff(c8, prepend=np.int16(0)), QBIN_HEADER)),
               ratio(n_nodes, rle_bytes(c8 - prev8, QBIN_HEADER))]
        rows.append(row)
        previous = p
    return columns, rows


def study_sismograms(path):
    """sismos.bin: int32 receivers, int32 samples, then per sample (time, p_r...)."""
    dims = np.fromfile(path, dtype=np.int32, count=2)
    n_rec, n_samples = int(dims[0]), int(dims[1])
    table = np.fromfile(path, dtype=np.float32, offset=8).reshape(n_samples, n_rec + 1)
    columns = ["receiver", "raw_rle", "q16_rle", "q8_rle",
               "q8_diff_time_rle", "leading_zeros"]
    rows = []
    for r in range(n_rec):
        s = np.ascontiguousarray(table[:, r + 1])
        q8 = quantize(s, 8)
        d8 = np.diff(q8.astype(np.int16), prepend=np.int16(0))
        rows.append([r,
                     ratio(n_samples, rle_bytes(s)),
                     ratio(n_samples, rle_bytes(quantize(s, 16), QBIN_HEADER)),
                     ratio(n_samples, rle_bytes(q8, QBIN_HEADER)),
                     ratio(n_samples, rle_bytes(d8, QBIN_HEADER)),
                     int(np.argmax(s != 0)) if np.any(s != 0) else n_samples])
    return columns, rows


def write_table(path, columns, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([columns] + rows)
    print(" ".join(f"{c:>17}" for c in columns))
    for row in rows:
        print(" ".join(f"{v:>17.2f}" if isinstance(v, float) else f"{v:>17d}" for v in row))
    print(f"-> {path}\n")


def plot(columns, rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, label, style in (("raw_rle", "float32 + RLE", "o-"),
                               ("q16_rle", "16 bits + RLE", "o-"),
                               ("q8_rle", "8 bits + RLE", "o-"),
                               ("q16_raw", "16 bits, no RLE", "--"),
                               ("q8_raw", "8 bits, no RLE", "--")):
        idx = columns.index(name)
        ax.plot(steps, [r[idx] for r in rows], style, label=label, markersize=4)
    ax.axhline(1.0, color="grey", linestyle=":", label="no gain")
    ax.set_yscale("log")
    ax.set(xlabel="Time step", ylabel="Compression ratio (float32 / file)",
           title="Snapshot compression ratio over the simulation")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(f"-> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshots", nargs="?", default="snaps", type=Path)
    parser.add_argument("--sismos", default="sismos.bin", type=Path)
    parser.add_argument("-o", "--output", default="rle_explore.png")
    args = parser.parse_args()

    columns, rows = study_snapshots(args.snapshots)
    write_table("rle_explore_snapshots.csv", columns, rows)
    plot(columns, rows, args.output)
    if args.sismos.exists():
        write_table("rle_explore_sismograms.csv", *study_sismograms(args.sismos))


if __name__ == "__main__":
    main()
