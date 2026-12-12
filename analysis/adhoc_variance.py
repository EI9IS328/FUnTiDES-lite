#!/usr/bin/env python3
"""Variance ad-hoc : trois algorithmes comparés en précision ET en temps.

Mêmes méthodes et mêmes colonnes que l'in-situ C++ (--insitu-var-compare, fichier
insitu_variance_compare.csv), sur les mêmes snapshots (relus depuis le disque) :

  naive          E[x^2] - E[x]^2       deux sommes (numpy, float64)
  welford        Welford classique     boucle séquentielle (Python pur)
  welford_chan   Welford par « voie » + fusion de Chan : les données sont
                 découpées en P blocs ; chaque bloc est parcouru par Welford (les P
                 blocs avancent ensemble, en numpy), puis les P résultats partiels
                 sont fusionnés avec les formules de Chan. C'est exactement le
                 schéma d'un parallel_reduce (threads/GPU) ou d'un MPI_Allreduce.
  référence      deux passes en long double (moyenne, puis somme des écarts^2)

Variance de population (ddof = 0). L'option --offsets ajoute une constante aux
valeurs avant le calcul : la vraie variance ne change pas, mais |moyenne| / écart-
type grandit, ce qui fait apparaître l'instabilité de la formule naïve.

ATTENTION aux temps : Python pur (welford) contre numpy (naive, chan) ne mesure pas
seulement l'algorithme mais aussi le langage. Pour comparer les algorithmes à
armes égales, utilise les temps C++ de l'in-situ ; ici, ce sont les erreurs qui
comptent, et le coût de lecture (t_read_s) que l'in-situ n'a pas.

Usage :
    python3 analysis/adhoc_variance.py --snap-dir snapshots --out analyse_adhoc \
        [--offsets 0,1e3,1e5,1e7] [--stride 1] [--lanes 1024] [--sismo-dir sismos]
Sorties : variance_compare_snapshots.csv (et variance_compare_sismos.csv),
          fig_variance_compare.png (erreur et temps par méthode et par décalage).
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adhoc_io as io  # noqa: E402

COLS = ["iteration", "offset", "var_ref", "var_naive", "var_welford", "var_welford_chan",
        "relerr_naive", "relerr_welford", "relerr_welford_chan", "t_naive_s", "t_welford_seq_s",
        "t_welford_chan_s", "t_read_s", "t_ref_s", "offset_over_std"]


def var_reference(x, offset):
    v = x.astype(np.longdouble) + np.longdouble(offset)
    m = v.mean()
    return float(((v - m) ** 2).mean())


def var_naive(x, offset):
    v = x.astype(np.float64) + offset
    n = v.size
    return float((v * v).sum() / n - (v.sum() / n) ** 2)


def var_welford_sequential(x, offset):
    n, mean, m2 = 0.0, 0.0, 0.0
    for f in (x.astype(np.float64) + offset).tolist():
        n += 1.0
        d = f - mean
        mean += d / n
        m2 += d * (f - mean)
    return m2 / n if n else 0.0


def var_welford_chan(x, offset, lanes):
    """P voies Welford en parallèle (numpy), puis fusion de Chan (arbre binaire)."""
    v = x.astype(np.float64) + offset
    n_total = v.size
    L = -(-n_total // lanes)                         # longueur d'une voie
    pad = lanes * L - n_total
    mat = np.concatenate([v, np.full(pad, np.nan)]).reshape(lanes, L)
    cnt = np.zeros(lanes)
    mean = np.zeros(lanes)
    m2 = np.zeros(lanes)
    for j in range(L):                               # un pas de Welford par voie
        col = mat[:, j]
        ok = ~np.isnan(col)
        cnt[ok] += 1.0
        d = np.where(ok, col - mean, 0.0)
        mean[ok] += d[ok] / cnt[ok]
        m2[ok] += d[ok] * (col[ok] - mean[ok])
    # fusion de Chan, deux à deux (comme la réduction d'un parallel_reduce)
    while len(cnt) > 1:
        if len(cnt) % 2:
            cnt, mean, m2 = [np.append(a, b) for a, b in ((cnt, 0.0), (mean, 0.0), (m2, 0.0))]
        a, b = slice(0, None, 2), slice(1, None, 2)
        n = cnt[a] + cnt[b]
        d = mean[b] - mean[a]
        safe = np.where(n > 0, n, 1.0)
        m2 = m2[a] + m2[b] + d * d * cnt[a] * cnt[b] / safe
        mean = mean[a] + d * cnt[b] / safe
        cnt = n
    return float(m2[0] / cnt[0])


def rel(v, ref):
    return abs(v - ref) / abs(ref) if ref != 0 else abs(v)


def timed(f, *a):
    t = time.perf_counter()
    r = f(*a)
    return r, time.perf_counter() - t


def compare_one(x, offsets, lanes, it, t_read):
    rows = []
    for off in offsets:
        ref, t_ref = timed(var_reference, x, off)
        nv, t_n = timed(var_naive, x, off)
        wf, t_w = timed(var_welford_sequential, x, off)
        wc, t_c = timed(var_welford_chan, x, off, lanes)
        rows.append([it, off, ref, nv, wf, wc, rel(nv, ref), rel(wf, ref), rel(wc, ref),
                     t_n, t_w, t_c, t_read, t_ref,
                     abs(off) / np.sqrt(ref) if ref > 0 else float('inf')])
    return rows


def plot(plt, out, rows, offsets):
    arr = np.array(rows, dtype=float)
    offs = sorted(set(arr[:, 1]))
    methods = [("naïve E[x²]−E[x]²", 6, 9, io.ORANGE), ("Welford classique", 7, 10, io.BLUE),
               ("Welford + Chan", 8, 11, io.AQUA)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(offs))
    w = 0.26
    for k, (name, ce, ct, col) in enumerate(methods):
        err = [max(np.median(arr[arr[:, 1] == o, ce]), 1e-17) for o in offs]
        tim = [np.median(arr[arr[:, 1] == o, ct]) for o in offs]
        a1.bar(x + (k - 1) * w, err, w, color=col, label=name)
        a2.bar(x + (k - 1) * w, tim, w, color=col, label=name)
    for a, yl, ti in ((a1, "erreur relative (médiane sur les snapshots)", "Précision"),
                      (a2, "temps (s, médiane)", "Temps ad-hoc (Python/numpy)")):
        a.set_yscale("log")
        a.set_xticks(x)
        a.set_xticklabels([f"{o:g}" for o in offs])
        a.set_xlabel("décalage ajouté aux valeurs")
        a.set_ylabel(yl)
        a.set_title(ti)
    a1.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_variance_compare.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snap-dir", required=True)
    ap.add_argument("--sismo-dir")
    ap.add_argument("--out", default="analyse_adhoc")
    ap.add_argument("--offsets", default="0,1e3,1e5,1e7")
    ap.add_argument("--stride", type=int, default=1, help="un snapshot sur N")
    ap.add_argument("--lanes", type=int, default=1024, help="nombre de blocs « parallèles » pour Chan")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    offsets = [float(s) for s in args.offsets.split(",")]
    probe = io.Probe("variance")
    plt = io.setup_plot()

    rows = []
    for it, path in io.list_snapshots(args.snap_dir)[:: max(1, args.stride)]:
        t = time.perf_counter()
        x = io.read_snapshot(path, probe)
        t_read = time.perf_counter() - t
        rows += compare_one(x, offsets, args.lanes, it, t_read)
    io.write_csv(os.path.join(args.out, "variance_compare_snapshots.csv"), COLS, rows)
    plot(plt, args.out, rows, offsets)

    if args.sismo_dir:
        data, _, _ = io.load_sismos(args.sismo_dir, probe)
        srows = []
        for r in range(data.shape[0]):
            srows += compare_one(data[r], offsets, min(args.lanes, 64), r, 0.0)
        io.write_csv(os.path.join(args.out, "variance_compare_sismos.csv"), COLS[:], srows)

    arr = np.array(rows, dtype=float)
    print("Erreur relative MÉDIANE sur les snapshots, et temps médian (s)")
    print("décalage  |décalage|/écart-type   err naïve     err Welford   err Welford+Chan   | t naïve   t Welford   t Chan")
    for o in sorted(set(arr[:, 1])):
        m = arr[:, 1] == o
        print(f"{o:9g}  {np.median(arr[m, 14]):12.2e}   "
              + "  ".join(f"{np.median(arr[m, c]):11.2e}" for c in (6, 7, 8)) + "   | "
              + "  ".join(f"{np.median(arr[m, c]):8.4f}" for c in (9, 10, 11)))
    probe.save(args.out)


if __name__ == "__main__":
    main()
