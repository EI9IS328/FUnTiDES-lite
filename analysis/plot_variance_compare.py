#!/usr/bin/env python3
"""Figure : variance ad-hoc (calcul naïf) contre variance in-situ (Welford, Welford + Chan).

Compare, pour les MÊMES snapshots (mêmes itérations) et les mêmes décalages :

  ad-hoc  naïf E[x²]−E[x]²   fichier lu sur disque, puis calcul numpy
                             temps = t_read_s + t_naive_s     (adhoc_variance.py)
  in-situ Welford classique  champ copié du GPU vers l'hôte, boucle séquentielle
                             temps = t_copy_s + t_welford_seq_s (insitu_variance_compare.csv)
  in-situ Welford + Chan     parallel_reduce sur le device, seul le résultat remonte
                             temps = t_welford_chan_s

Précision : erreur relative à la référence deux passes en long double.
Les deux CSV viennent du même run : `--snapshots` (pour l'ad-hoc) et
`--insitu-var-compare` (pour l'in-situ).

Les temps ad-hoc (Python/numpy) et in-situ (C++/Kokkos) mélangent workflow et
langage : la lecture du fichier (t_read_s) est la part « workflow » que l'in-situ
n'a pas, le reste dépend de l'implémentation.

Usage :
    python3 analysis/plot_variance_compare.py \
        --adhoc analyse_adhoc/variance_compare_snapshots.csv \
        --insitu insitu/insitu_variance_compare.csv --out analyse_adhoc
Sorties : fig_variance_adhoc_vs_insitu.png, variance_adhoc_vs_insitu.csv
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adhoc_io as io  # noqa: E402


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {(int(float(r["iteration"])), float(r["offset"])): {k: float(v) for k, v in r.items()}
            for r in rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adhoc", required=True)
    ap.add_argument("--insitu", required=True)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    A, I = read(args.adhoc), read(args.insitu)
    keys = sorted(set(A) & set(I))
    if not keys:
        raise SystemExit("Aucune (itération, décalage) commune entre les deux CSV")
    offsets = sorted({k[1] for k in keys})

    # une ligne par (itération, décalage) : erreurs et temps des trois approches
    out_rows = []
    for k in keys:
        a, i = A[k], I[k]
        out_rows.append([k[0], k[1], a["relerr_naive"], i["relerr_welford"], i["relerr_welford_chan"],
                         a["t_read_s"], a["t_naive_s"], i["t_copy_s"], i["t_welford_seq_s"],
                         i["t_welford_chan_s"]])
    io.write_csv(os.path.join(args.out, "variance_adhoc_vs_insitu.csv"),
                 ["iteration", "offset", "relerr_adhoc_naive", "relerr_insitu_welford",
                  "relerr_insitu_welford_chan", "t_adhoc_read_s", "t_adhoc_naive_s",
                  "t_insitu_copy_s", "t_insitu_welford_s", "t_insitu_welford_chan_s"], out_rows)
    R = np.array(out_rows, dtype=float)

    plt = io.setup_plot()
    names = ["ad-hoc : naïf", "in-situ : Welford", "in-situ : Welford + Chan"]
    cols = [io.ORANGE, io.BLUE, io.AQUA]
    x = np.arange(len(offsets))
    w = 0.26
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for j, (nm, c) in enumerate(zip(names, cols)):
        err = [max(np.median(R[R[:, 1] == o, 2 + j]), 1e-17) for o in offsets]
        a1.bar(x + (j - 1) * w, err, w, color=c, label=nm)
    a1.set_yscale("log")
    a1.set_ylabel("erreur relative (médiane sur les snapshots)")
    a1.set_title("Précision")
    a1.legend(loc="upper left")

    # temps : ad-hoc = lecture + calcul (empilés), in-situ Welford = copie + calcul
    for jj, o in enumerate(offsets):
        m = R[:, 1] == o
        read_t, naive_t = np.median(R[m, 5]), np.median(R[m, 6])
        copy_t, wel_t, chan_t = np.median(R[m, 7]), np.median(R[m, 8]), np.median(R[m, 9])
        a2.bar(jj - w, read_t, w, color=io.ORANGE, alpha=0.45, hatch="//", edgecolor=io.SURFACE,
               label="lecture du fichier" if jj == 0 else None)
        a2.bar(jj - w, naive_t, w, bottom=read_t, color=io.ORANGE,
               label="calcul (numpy)" if jj == 0 else None)
        a2.bar(jj, copy_t, w, color=io.BLUE, alpha=0.45, hatch="//", edgecolor=io.SURFACE,
               label="copie GPU→hôte" if jj == 0 else None)
        a2.bar(jj, wel_t, w, bottom=copy_t, color=io.BLUE, label="calcul Welford (hôte)" if jj == 0 else None)
        a2.bar(jj + w, chan_t, w, color=io.AQUA, label="calcul Welford + Chan (device)" if jj == 0 else None)
    a2.set_yscale("log")
    a2.set_ylabel("temps par snapshot (s, médiane)")
    a2.set_title("Temps (workflow ad-hoc contre in-situ)")
    lo, hi = a2.get_ylim()
    a2.set_ylim(lo, hi * 8)  # room for the legend above the bars
    a2.legend(loc="upper center", fontsize=7.5, ncol=2)
    for a in (a1, a2):
        a.set_xticks(x)
        a.set_xticklabels([f"{o:g}" for o in offsets])
        a.set_xlabel("décalage ajouté aux valeurs")
    fig.text(0.01, 0.01, "temps ad-hoc = Python/numpy ; in-situ = C++/Kokkos : la part « lecture du fichier » "
             "est la seule qui relève du workflow seul", fontsize=8, color=io.INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = os.path.join(args.out, "fig_variance_adhoc_vs_insitu.png")
    fig.savefig(path, dpi=150)
    print("->", path)
    print("décalage   err ad-hoc naïf   err in-situ Welford   err in-situ W+Chan  |  t ad-hoc(lect.+calc)  t W(copie+calc)  t W+Chan")
    for o in offsets:
        m = R[:, 1] == o
        print(f"{o:9g}  " + "  ".join(f"{np.median(R[m, c]):16.2e}" for c in (2, 3, 4)) + "  | "
              f"{np.median(R[m, 5] + R[m, 6]):10.4f}  {np.median(R[m, 7] + R[m, 8]):10.4f}  {np.median(R[m, 9]):10.4f}")


if __name__ == "__main__":
    main()
