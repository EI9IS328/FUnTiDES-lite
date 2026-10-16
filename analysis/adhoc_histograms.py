#!/usr/bin/env python3
"""Analyses ad-hoc, partie 1 : statistiques descriptives et histogrammes.

Lit les snapshots (et les sismos) écrits par le workflow du TP1 et produit :
    snapshot_stats.csv     min, max, moyenne, variance, asymétrie, aplatissement,
                           énergie, nombre de zéros, fraction de nœuds actifs, par snapshot
    sismo_stats.csv        mêmes statistiques par récepteur (+ pic, temps du pic, distance)
    histograms.json        bornes et comptages (lin et log10|p|) par snapshot et par récepteur
                           = RÉFÉRENCE exacte à retrouver en in-situ
    fig_hist_global.png    distribution des valeurs sur toute la simulation
    fig_hist_evolution.png évolution de l'histogramme au cours du temps
    fig_hist_snapshots.png histogrammes de quelques instants
    fig_stats_time.png     évolution temporelle des statistiques
    fig_sismo_hist.png / fig_sismo_amplitude.png   (si --sismo-dir)
    timings_histograms.json  sondes : temps de lecture / calcul / tracé, octets lus

Usage :
    python3 analysis/adhoc_histograms.py --snap-dir snapshots --sismo-dir sismos --out analyse_adhoc

Pourquoi deux passes ? Les bornes de l'histogramme (max |p|, plus petite valeur
non nulle) ne sont connues qu'après avoir vu TOUTES les données. En ad-hoc c'est
gratuit (on relit ou on garde en mémoire) ; en in-situ, c'est la vraie difficulté
(voir le tableau de classement dans le rapport).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adhoc_io as io  # noqa: E402


# ----------------------------------------------------------------------------
# Statistiques descriptives (calcul en float64)
# ----------------------------------------------------------------------------
def describe(values):
    """min, max, moyenne, variance, asymétrie, aplatissement (excès), énergie, nb de zéros."""
    v = values.astype(np.float64)
    mean = v.mean()
    c = v - mean
    m2, m3, m4 = (c ** 2).mean(), (c ** 3).mean(), (c ** 4).mean()
    nz = values[values != 0]
    return {
        "min": float(v.min()), "max": float(v.max()), "mean": float(mean), "var": float(m2),
        "skew": float(m3 / m2 ** 1.5) if m2 > 0 else 0.0,
        "kurt_excess": float(m4 / m2 ** 2 - 3.0) if m2 > 0 else 0.0,
        "energy": float((v ** 2).sum()),                  # somme des p^2 sur les nœuds
        "rms": float(np.sqrt((v ** 2).mean())),
        "max_abs": float(np.abs(v).max()),
        "n_zero": int((values == 0).sum()),
        "min_nonzero_abs": float(np.abs(nz).min()) if nz.size else 0.0,
    }


def hist_lin(values, edges):
    return np.histogram(values, bins=edges)[0]


def hist_log(values, edges):
    """Histogramme de log10|p| sur les valeurs non nulles.
    Retourne (comptages, nombre de valeurs non nulles plus petites que la borne basse)."""
    a = np.abs(values[values != 0]).astype(np.float64)
    la = np.log10(a)
    counts = np.histogram(la, bins=edges)[0]
    return counts, int((la < edges[0]).sum())


STAT_COLS = ["min", "max", "mean", "var", "skew", "kurt_excess", "energy", "rms", "max_abs",
             "n_zero", "min_nonzero_abs"]


# ----------------------------------------------------------------------------
# Snapshots
# ----------------------------------------------------------------------------
def analyse_snapshots(args, probe, out):
    snaps = io.list_snapshots(args.snap_dir)
    dt = io.snapshot_dt(args.snap_dir, args.dt)
    total_bytes = sum(os.path.getsize(p) for _, p in snaps)
    keep = total_bytes <= args.max_cache_gb * 1e9
    print(f"{len(snaps)} snapshots, {total_bytes / 1e6:.0f} Mo ; "
          f"{'gardés en mémoire' if keep else 'relus à la 2e passe'}")

    # --- passe 1 : statistiques + bornes globales ---------------------------
    stats, cache = [], []
    for it, path in snaps:
        p = io.read_snapshot(path, probe)
        with probe.timer("compute"):
            stats.append(describe(p))
        if keep:
            cache.append(p)
    n_nodes = None
    with probe.timer("compute"):
        amax = max(s["max_abs"] for s in stats)
        lin_edges = np.linspace(-amax, amax, args.bins + 1) if amax > 0 else np.linspace(-1, 1, args.bins + 1)
        # Les valeurs très petites (queue exponentielle du front, flottants dénormalisés
        # jusqu'à 1e-45) étireraient l'échelle sur ~40 décades : on borne la plage à
        # `dyn_range` décades sous le maximum et on compte le reste à part (underflow).
        hi = np.ceil(np.log10(max(amax, 1e-30)))
        lo = hi - args.dyn_range
        log_edges = np.linspace(lo, hi, args.log_bins + 1)

    # --- passe 2 : histogrammes + fraction de nœuds actifs ------------------
    lin_counts, log_counts, active, underflow = [], [], [], []
    for k, (it, path) in enumerate(snaps):
        p = cache[k] if keep else io.read_snapshot(path, probe)
        n_nodes = p.size
        with probe.timer("compute"):
            lin_counts.append(hist_lin(p, lin_edges))
            c, u = hist_log(p, log_edges)
            log_counts.append(c)
            underflow.append(u)
            active.append(float((np.abs(p) > args.active_rel * amax).mean()) if amax > 0 else 0.0)
    lin_counts, log_counts = np.array(lin_counts), np.array(log_counts)
    times = np.array([it * dt for it, _ in snaps])
    iters = [it for it, _ in snaps]

    io.write_csv(os.path.join(out, "snapshot_stats.csv"),
                 ["iteration", "time_s"] + STAT_COLS + ["active_fraction"],
                 [[it, it * dt] + [s[c] for c in STAT_COLS] + [a]
                  for (it, _), s, a in zip(snaps, stats, active)])

    ref = {"iterations": iters, "times_s": times.tolist(), "n_nodes": n_nodes,
           "max_abs_global": amax, "active_rel_threshold": args.active_rel,
           "lin": {"edges": lin_edges.tolist(), "counts": lin_counts.tolist()},
           "log10abs": {"edges": log_edges.tolist(), "counts": log_counts.tolist(),
                        "n_zero": [s["n_zero"] for s in stats], "underflow": underflow,
                        "dyn_range_decades": args.dyn_range}}
    return ref, stats, active, times, lin_edges, log_edges, lin_counts, log_counts, underflow


def plot_snapshots(plt, out, stats, active, times, lin_edges, log_edges, lin_counts, log_counts, underflow):
    lc = 0.5 * (log_edges[1:] + log_edges[:-1])
    nz = [s["n_zero"] for s in stats]
    n_nodes = int(lin_counts[0].sum())

    # 1) distribution globale
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    pooled = log_counts.sum(axis=0)
    a1.bar(lc, pooled, width=(log_edges[1] - log_edges[0]) * 0.9, color=io.BLUE)
    a1.set_yscale("log")
    a1.set_ylim(1, pooled.max() * 200)          # place pour le texte, sans chevaucher les barres
    a1.set_xlabel("log10 |p|")
    a1.set_ylabel("nombre de valeurs (tous snapshots)")
    a1.set_title("Amplitudes (échelle log)")
    tot = n_nodes * len(stats)
    a1.text(0.02, 0.95, f"{100 * sum(nz) / tot:.1f} % des valeurs sont exactement 0 (onde pas arrivée)\n"
            f"{100 * sum(underflow) / tot:.1f} % sont non nulles mais < 10^{log_edges[0]:g} (hors échelle)",
            transform=a1.transAxes, va="top", fontsize=8.5, color=io.INK2)
    ce = 0.5 * (lin_edges[1:] + lin_edges[:-1])
    a2.bar(ce, lin_counts.sum(axis=0), width=(lin_edges[1] - lin_edges[0]) * 0.9, color=io.ORANGE)
    a2.set_yscale("log")
    a2.set_xlabel("p")
    a2.set_ylabel("nombre de valeurs")
    a2.set_title("Valeurs signées (bins linéaires)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_hist_global.png"), dpi=150)
    plt.close(fig)

    # 2) évolution de l'histogramme (temps x amplitude)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    z = np.log10(1.0 + log_counts.T)
    # une colonne par snapshot, largeur = intervalle le plus courant : les trous
    # (instants sans snapshot) restent vides au lieu d'être étirés
    w = float(np.min(np.diff(times))) if len(times) > 1 else 1.0
    for k, tk in enumerate(times):
        m = ax.pcolormesh([tk - w / 2, tk + w / 2], log_edges, z[:, [k]], cmap="Blues",
                          shading="flat", vmin=0, vmax=z.max())
    cb = fig.colorbar(m, ax=ax)
    cb.set_label("log10(1 + nombre de nœuds)")
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("log10 |p|")
    ax.set_title("Évolution de l'histogramme des amplitudes")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_hist_evolution.png"), dpi=150)
    plt.close(fig)

    # 3) trois instants : premier non nul, pic d'énergie, dernier
    en = np.array([s["energy"] for s in stats])
    first = int(np.argmax(en > 0)) if (en > 0).any() else 0
    picks = sorted({first, int(np.argmax(en)), len(en) - 1})
    cols = [io.BLUE, io.ORANGE, io.AQUA]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for c, k in zip(cols, picks):
        ax.step(ce, np.maximum(lin_counts[k], 0.5), where="mid", color=c, label=f"t = {times[k]:.3f} s")
    ax.set_yscale("log")
    ax.set_xlabel("p")
    ax.set_ylabel("nombre de nœuds")
    ax.set_title("Histogrammes de trois instants")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_hist_snapshots.png"), dpi=150)
    plt.close(fig)

    # 4) statistiques au cours du temps (un panneau = une grandeur)
    fig, axs = plt.subplots(2, 2, figsize=(9.5, 6.2), sharex=True)
    series = [("max |p|", [s["max_abs"] for s in stats]),
              ("rms de p", [s["rms"] for s in stats]),
              ("aplatissement (excès)", [s["kurt_excess"] for s in stats]),
              ("fraction de nœuds actifs", active)]
    tg, gaps = list(times), np.diff(times) > 3 * np.median(np.diff(times)) if len(times) > 2 else []
    for ax, (name, y) in zip(axs.ravel(), series):
        tx, yx = [], []
        for k in range(len(tg)):
            tx.append(tg[k]); yx.append(y[k])
            if k < len(gaps) and gaps[k]:       # trou : on interrompt la ligne
                tx.append(np.nan); yx.append(np.nan)
        ax.plot(tx, yx, color=io.BLUE, marker="o", markersize=4, markeredgecolor=io.SURFACE)
        ax.set_title(name)
        if "aplatissement" in name:            # varie sur plusieurs ordres de grandeur
            ax.set_yscale("log" if min(y) > 0 else "symlog")
    for ax in axs[1]:
        ax.set_xlabel("temps (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_stats_time.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Sismos
# ----------------------------------------------------------------------------
def analyse_sismos(args, probe, out, plt):
    data, dt, coords = io.load_sismos(args.sismo_dir, probe)
    nr, nt = data.shape
    src = np.array(args.src, dtype=np.float64)
    t = np.arange(nt) * dt
    rows, stats = [], []
    with probe.timer("compute"):
        for r in range(nr):
            s = data[r]
            d = describe(s)
            ip = int(np.argmax(np.abs(s)))
            dist = float(np.linalg.norm(coords[r] - src))
            d.update(peak_abs=float(abs(s[ip])), t_peak=float(t[ip]), distance=dist,
                     energy_dt=float((s.astype(np.float64) ** 2).sum() * dt))
            stats.append(d)
            rows.append([r, *coords[r], dist] + [d[c] for c in STAT_COLS] + [d["peak_abs"], d["t_peak"], d["energy_dt"]])

        amax = float(np.abs(data).max())
        edges = np.linspace(-amax, amax, args.bins + 1)
        counts = np.array([hist_lin(data[r], edges) for r in range(nr)])
    io.write_csv(os.path.join(out, "sismo_stats.csv"),
                 ["receiver", "x", "y", "z", "distance"] + STAT_COLS + ["peak_abs", "t_peak", "energy_dt"], rows)

    with probe.timer("plot"):
        order = np.argsort([s["distance"] for s in stats])
        picks = [order[0], order[len(order) // 2], order[-1]]
        ce = 0.5 * (edges[1:] + edges[:-1])
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for c, r in zip([io.BLUE, io.ORANGE, io.AQUA], picks):
            ax.step(ce, np.maximum(counts[r], 0.5), where="mid", color=c,
                    label=f"récepteur {r} (distance {stats[r]['distance']:.0f} m)")
        ax.set_yscale("log")
        ax.set_xlabel("pression au récepteur")
        ax.set_ylabel("nombre d'échantillons")
        ax.set_title("Histogramme des sismos (3 récepteurs)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_sismo_hist.png"), dpi=150)
        plt.close(fig)

        dist = np.array([s["distance"] for s in stats])
        pk = np.array([s["peak_abs"] for s in stats])
        ok = (dist > 0) & (pk > 0)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.loglog(dist[ok], pk[ok], "o", color=io.BLUE, markeredgecolor=io.SURFACE, label="pic |p| mesuré")
        if ok.sum() >= 2:
            ref = pk[ok][np.argmin(dist[ok])] * dist[ok].min() / np.sort(dist[ok])
            ax.loglog(np.sort(dist[ok]), ref, color=io.ORANGE, label="décroissance en 1/r")
        ax.set_xlabel("distance à la source (m)")
        ax.set_ylabel("amplitude maximale")
        ax.set_title("Pic des sismos selon la distance")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_sismo_amplitude.png"), dpi=150)
        plt.close(fig)

    return {"dt": dt, "n_receivers": nr, "n_samples": nt, "max_abs_global": amax,
            "lin": {"edges": edges.tolist(), "counts": counts.tolist()}}


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snap-dir", required=True, help="dossier des snapshots (nodes.bin, snapshot_*.bin)")
    ap.add_argument("--sismo-dir", help="dossier des sismos (sismos.bin, sismos_meta.json)")
    ap.add_argument("--out", default="analyse_adhoc", help="dossier de sortie")
    ap.add_argument("--dt", type=float, default=0.0, help="pas de temps (défaut : snapshots_meta.json)")
    ap.add_argument("--bins", type=int, default=64, help="nombre de classes de l'histogramme linéaire")
    ap.add_argument("--log-bins", type=int, default=60, help="nombre de classes de l'histogramme log10|p|")
    ap.add_argument("--dyn-range", type=float, default=10.0,
                    help="largeur (en décades sous max|p|) de l'histogramme log10|p| ; le reste est compté à part")
    ap.add_argument("--active-rel", type=float, default=1e-3,
                    help="un nœud est « actif » si |p| > active-rel x max|p| global")
    ap.add_argument("--src", type=float, nargs=3, default=[1010.0, 1010.0, 1010.0], metavar=("X", "Y", "Z"),
                    help="position de la source (pour les distances des sismos)")
    ap.add_argument("--max-cache-gb", type=float, default=1.5,
                    help="garde les snapshots en mémoire pour la 2e passe si leur volume est inférieur")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    probe = io.Probe("histograms")
    plt = io.setup_plot()

    snap_ref, stats, active, times, le, lg, lc, gc, under = analyse_snapshots(args, probe, args.out)
    with probe.timer("plot"):
        plot_snapshots(plt, args.out, stats, active, times, le, lg, lc, gc, under)
    reference = {"snapshots": snap_ref}

    if args.sismo_dir:
        reference["sismos"] = analyse_sismos(args, probe, args.out, plt)

    with open(os.path.join(args.out, "histograms.json"), "w") as f:
        json.dump(reference, f)
    t = probe.save(args.out)
    print(f"lecture {t['read_s']:.2f} s | calcul {t['compute_s']:.2f} s | tracé {t['plot_s']:.2f} s "
          f"| {t['bytes_read'] / 1e6:.0f} Mo lus ({t['files_read']} fichiers)")
    print(f"résultats dans {args.out}/")


if __name__ == "__main__":
    main()
