#!/usr/bin/env python3
"""Analyses ad-hoc, partie 2 : quelques algorithmes de ML exploratoires.

Trois analyses (numpy seul, aucune bibliothèque de ML) :

 A. POD / ACP des snapshots : combien de modes faut-il pour représenter l'onde ?
    (compressibilité du champ ; valeurs singulières par la matrice de Gram)
 B. k-means sur les nœuds : regroupe les nœuds par « signature temporelle »
    (quand l'onde passe, avec quelle amplitude) -> carte de régions.
 C. Régression linéaire pour la vitesse de propagation :
      - sur les sismos : temps d'arrivée = t0 + distance / c
      - sur les snapshots : rayon du front d'onde = c (t - t0)
    et SVD des sismogrammes (rang du jeu de signaux).

Sorties dans --out :
    ml_results.json            résultats chiffrés (référence pour la version in-situ)
    fig_pod_spectrum.png       valeurs singulières et énergie cumulée
    fig_pod_modes.png          3 premiers modes spatiaux (plan passant par la source)
    fig_kmeans.png             carte des régions, courbes moyennes, choix de k
    fig_velocity.png           régressions de la vitesse
    timings_ml.json            sondes : lecture / calcul / tracé

Usage :
    python3 analysis/adhoc_ml.py --snap-dir snapshots --sismo-dir sismos --out analyse_adhoc

Ces algorithmes ont besoin de TOUS les snapshots à la fois (POD, k-means sur les
signatures temporelles) : ils ne se calculent pas tels quels en flux. Voir le
tableau de classement du rapport pour leurs variantes in-situ approchées.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adhoc_io as io  # noqa: E402

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CHUNK = 250_000  # nœuds traités à la fois (limite la mémoire des produits float64)


# ----------------------------------------------------------------------------
# Chargement
# ----------------------------------------------------------------------------
def load_snapshots(args, probe):
    snaps = io.list_snapshots(args.snap_dir)[:: max(1, args.stride)]
    dt = io.snapshot_dt(args.snap_dir, args.dt)
    xyz = io.read_nodes(args.snap_dir, probe)
    X = np.empty((len(snaps), xyz.shape[0]), dtype=np.float32)
    for k, (_, path) in enumerate(snaps):
        X[k] = io.read_snapshot(path, probe, n_nodes=xyz.shape[0])
    return X, np.array([it for it, _ in snaps]), dt, xyz


# ----------------------------------------------------------------------------
# A. POD / ACP
# ----------------------------------------------------------------------------
def pod(X, n_modes_out=3):
    """POD par la matrice de Gram G = X X^T (n_snap x n_snap) : très économique
    quand n_snap << n_nœuds. Valeurs singulières sigma_i = sqrt(valeurs propres de G)."""
    n, N = X.shape
    G = np.zeros((n, n))
    for a in range(0, N, CHUNK):
        C = X[:, a:a + CHUNK].astype(np.float64)
        G += C @ C.T
    w, U = np.linalg.eigh(G)
    order = np.argsort(w)[::-1]
    w, U = np.clip(w[order], 0, None), U[:, order]
    sigma = np.sqrt(w)
    energy = w / w.sum() if w.sum() > 0 else w
    cum = np.cumsum(energy)

    def k_for(frac):
        return int(np.searchsorted(cum, frac) + 1)

    # modes spatiaux phi_i = X^T u_i / sigma_i
    modes = []
    for i in range(min(n_modes_out, n)):
        if sigma[i] <= 1e-12 * sigma[0]:
            break
        phi = np.empty(N)
        for a in range(0, N, CHUNK):
            phi[a:a + CHUNK] = (X[:, a:a + CHUNK].astype(np.float64).T @ U[:, i]) / sigma[i]
        modes.append(phi.astype(np.float32))

    # vérification : l'erreur de projection sur k modes = sqrt(1 - énergie cumulée)
    def proj_error(k):
        Uk = U[:, :k]
        num = 0.0
        for a in range(0, N, CHUNK):
            C = X[:, a:a + CHUNK].astype(np.float64)
            num += ((C - Uk @ (Uk.T @ C)) ** 2).sum()
        return float(np.sqrt(num / w.sum()))

    k_chk = min(3, n)
    return {"n_snapshots": n, "n_nodes": N, "sigma": sigma.tolist(), "energy": energy.tolist(),
            "cumulative_energy": cum.tolist(),
            "k90": k_for(0.90), "k99": k_for(0.99), "k999": k_for(0.999),
            "check": {"k": k_chk, "error_projection": proj_error(k_chk),
                      "error_from_spectrum": float(np.sqrt(max(0.0, 1 - cum[k_chk - 1])))},
            "compression_ratio_k99": float(n * N / (k_for(0.99) * (N + n)))}, modes


# ----------------------------------------------------------------------------
# B. k-means (numpy)
# ----------------------------------------------------------------------------
def sqdist(A, C):
    return np.maximum((A * A).sum(1)[:, None] - 2.0 * A @ C.T + (C * C).sum(1)[None, :], 0.0)


def kmeans(F, k, rng, n_iter=60, n_init=3):
    """Algorithme de Lloyd, initialisation k-means++, meilleur de n_init essais."""
    best = None
    for _ in range(n_init):
        C = F[rng.integers(len(F))][None, :].copy()
        for _ in range(1, k):                                   # k-means++
            d2 = sqdist(F, C).min(1)
            C = np.vstack([C, F[rng.choice(len(F), p=d2 / d2.sum())]]) if d2.sum() > 0 else \
                np.vstack([C, F[rng.integers(len(F))]])
        for _ in range(n_iter):
            lab = sqdist(F, C).argmin(1)
            Cn = np.array([F[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(Cn, C, atol=1e-6):
                C = Cn
                break
            C = Cn
        inertia = float(sqdist(F, C).min(1).sum())
        if best is None or inertia < best[0]:
            best = (inertia, C)
    return best[1], best[0]


def silhouette(F, lab, k):
    D = np.sqrt(sqdist(F, F))
    s = np.zeros(len(F))
    for i in range(len(F)):
        own = lab == lab[i]
        a = D[i, own].sum() / max(own.sum() - 1, 1)
        b = min((D[i, lab == j].mean() for j in range(k) if j != lab[i] and (lab == j).any()), default=0.0)
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def node_features(X):
    """Signature d'un nœud = enveloppe temporelle |p|(t)/max_t|p| (forme : QUAND l'onde
    passe) + log10 de son amplitude maximale mise à l'échelle [0,1] (COMBIEN)."""
    A = np.abs(X).T                                         # N x n_snap
    amax = A.max(1)
    env = A / np.maximum(amax, 1e-30)[:, None]
    amp = np.log10(np.maximum(amax, 1e-30))
    lo, hi = np.percentile(amp, 1), np.percentile(amp, 99)
    amp = np.clip((amp - lo) / max(hi - lo, 1e-12), 0, 1)
    return np.hstack([env, amp[:, None]]).astype(np.float32)


def kmeans_regions(X, args, rng):
    F = node_features(X)
    N = len(F)
    fit_idx = rng.choice(N, size=min(args.kmeans_sample, N), replace=False)
    Fs = F[fit_idx]
    sil_idx = rng.choice(len(Fs), size=min(2500, len(Fs)), replace=False)

    scan = []
    for k in range(2, args.kmax + 1):
        C, inertia = kmeans(Fs, k, rng, n_init=2)
        lab = sqdist(Fs[sil_idx], C).argmin(1)
        scan.append({"k": k, "inertia": inertia, "silhouette": silhouette(Fs[sil_idx], lab, k)})
    k_best = args.k or max(scan, key=lambda d: d["silhouette"])["k"]

    C, inertia = kmeans(Fs, k_best, rng, n_init=5)
    labels = np.empty(N, dtype=np.int16)
    for a in range(0, N, CHUNK):
        labels[a:a + CHUNK] = sqdist(F[a:a + CHUNK], C).argmin(1)

    # numérotation stable : par temps moyen de présence de l'onde (centre de masse de l'enveloppe)
    t_idx = np.arange(X.shape[0])
    com = (C[:, :-1] * t_idx).sum(1) / np.maximum(C[:, :-1].sum(1), 1e-12)
    order = np.argsort(com)
    remap = np.empty(k_best, dtype=int)
    remap[order] = np.arange(k_best)
    labels = remap[labels].astype(np.int16)
    # courbes moyennes |p|(t) de chaque région (valeurs réelles, pas normalisées)
    curves = np.array([np.abs(X[:, labels == j]).mean(1) if (labels == j).any() else np.zeros(X.shape[0])
                       for j in range(k_best)])
    sizes = np.bincount(labels, minlength=k_best)
    return labels, {"k": int(k_best), "scan": scan, "sizes": sizes.tolist(),
                    "size_fraction": (sizes / N).tolist(), "inertia_fit_sample": inertia,
                    "fit_sample": int(len(Fs))}, curves


# ----------------------------------------------------------------------------
# C. Vitesse de propagation (régression) + SVD des sismogrammes
# ----------------------------------------------------------------------------
def node_maps(X, iters, arrival_rel=1e-3):
    """Cartes par nœud sur toute la séquence : max |p|, première arrivée, instant du pic.
    Mêmes définitions que la classe NodeMaps du code in-situ (insitu_analysis.h) :
      premiere arrivee = 1er snapshot où |p| >= arrival_rel * (max global |p| vu jusque-là)
    Ici X contient tous les snapshots (l'ad-hoc les a tous) ; en in-situ, les cartes
    se mettent à jour pas à pas avec 3 valeurs par nœud."""
    n, N = X.shape
    max_abs = np.zeros(N, dtype=np.float32)
    t_first = np.full(N, -1, dtype=np.int64)
    t_peak = np.full(N, -1, dtype=np.int64)
    m_run = 0.0
    for k in range(n):
        a = np.abs(X[k]).astype(np.float64)
        m_run = max(m_run, float(a.max()))
        pos = a > 0
        new_first = pos & (t_first < 0) & (a >= arrival_rel * m_run)
        t_first[new_first] = iters[k]
        upd = pos & (a > max_abs.astype(np.float64))
        max_abs[upd] = a[upd].astype(np.float32)
        t_peak[upd] = iters[k]
    return max_abs, t_first, t_peak, m_run


def map_features(max_abs, t_first, t_peak, m_run, dt, last_it):
    """3 descripteurs par nœud (identiques à KMeansMaps du code in-situ) :
    t_first/t_fin, t_pic/t_fin (jamais atteint : 1) et log10(max|p|) borné à 10 décades."""
    t_end = max(1, last_it) * dt
    f0 = np.where(t_first < 0, 1.0, t_first * dt / t_end)
    f1 = np.where(t_peak < 0, 1.0, t_peak * dt / t_end)
    lo = np.log10(m_run) - 10.0 if m_run > 0 else -10.0
    m = max_abs.astype(np.float64)
    v = np.where(m > 1e-300, np.log10(np.maximum(m, 1e-300)), lo)
    f2 = (np.clip(v, lo, lo + 10.0) - lo) / 10.0
    return np.stack([f0, f1, f2], axis=1)


def kmeans_on_maps(F, k, rng, sample=100_000):
    """k-means (Lloyd, k-means++) appris sur un échantillon, étiquettes sur tous les nœuds ;
    clusters numérotés par temps de première arrivée croissant du centre."""
    fit_idx = rng.choice(len(F), size=min(sample, len(F)), replace=False)
    C, _ = kmeans(F[fit_idx], k, rng, n_iter=100, n_init=3)
    lab = np.empty(len(F), dtype=np.int64)
    inertia = 0.0
    for a0 in range(0, len(F), CHUNK):
        d = sqdist(F[a0:a0 + CHUNK], C)
        lab[a0:a0 + CHUNK] = d.argmin(1)
        inertia += float(d.min(1).sum())
    order = np.argsort(C[:, 0])
    remap = np.empty(k, dtype=np.int64)
    remap[order] = np.arange(k)
    lab = remap[lab]
    C = C[order]
    return lab, {"k": int(k), "centroids": C.tolist(), "sizes": np.bincount(lab, minlength=k).tolist(),
                 "inertia": inertia, "fit_sample": int(len(fit_idx)),
                 "features": ["t_first/t_end", "t_peak/t_end", "log10_max_abs_scaled"]}


def ols(x, y):
    """Droite y = a + b x par moindres carrés ; erreur-type de la pente et R^2."""
    n = len(x)
    A = np.vstack([np.ones(n), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    s2 = (res ** 2).sum() / max(n - 2, 1)
    se_b = float(np.sqrt(s2 / ((x - x.mean()) ** 2).sum())) if n > 2 else float("nan")
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"intercept": float(coef[0]), "slope": float(coef[1]), "slope_stderr": se_b,
            "r2": float(1 - (res ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
            "n": int(n), "residual_rms": float(np.sqrt((res ** 2).mean()))}, res


def pick_arrival(s, dt, coarse_rel=0.02, window=0.25):
    """Temps de l'arrivée directe : franchissement grossier (2 % du max) puis pic de |s|
    dans une fenêtre courte (évite les réflexions tardives)."""
    a = np.abs(s.astype(np.float64))
    i0 = int(np.argmax(a >= coarse_rel * a.max()))
    i1 = min(len(a), i0 + int(round(window / dt)))
    return float((i0 + int(np.argmax(a[i0:i1]))) * dt)


def velocity_from_sismos(data, dt, coords, src):
    dist = np.linalg.norm(coords - np.array(src), axis=1)
    keep = dist > 0
    t_pick = np.array([pick_arrival(data[r], dt) for r in range(len(data))])
    fit, res = ols(dist[keep], t_pick[keep])          # t = t0 + d / c  ->  pente = 1/c
    c = 1.0 / fit["slope"]
    return {"c_estimated": float(c), "c_stderr": float(fit["slope_stderr"] * c ** 2),
            "source_delay_t0": fit["intercept"], "r2": fit["r2"], "n_receivers": fit["n"],
            "residual_rms_s": fit["residual_rms"]}, dist, t_pick, fit


def velocity_from_snapshots(X, iters, dt, xyz, src, margin=30.0, r_min=100.0):
    """Rayon de la crête = distance à la source du nœud où |p| est maximal, en fonction
    du temps (la crête de l'ondelette se propage à c ; un seuil relatif sur le « front »
    serait biaisé car l'amplitude décroît en 1/r). Valable tant que la crête n'a pas
    touché une face. Même règle que le code in-situ (--insitu-velocity)."""
    r = np.linalg.norm(xyz.astype(np.float64) - np.array(src, dtype=np.float64), axis=1)
    lo, hi = xyz.min(0), xyz.max(0)
    r_free = float(min((np.array(src) - lo).min(), (hi - np.array(src)).min())) - margin
    t, rf = [], []
    for k, it in enumerate(iters):
        a = np.abs(X[k])
        if a.max() <= 0:
            continue
        rr = float(r[int(np.argmax(a))])
        if r_min <= rr <= r_free:
            t.append(it * dt); rf.append(rr)
    if len(t) < 3:
        return None
    fit, _ = ols(np.array(t), np.array(rf))
    return {"c_estimated": fit["slope"], "c_stderr": fit["slope_stderr"], "r2": fit["r2"],
            "n_snapshots_used": fit["n"], "free_radius_m": r_free,
            "t": t, "front_radius": rf, "fit_intercept": fit["intercept"]}


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_pod(plt, out, res, modes, xyz, src):
    s = np.array(res["sigma"])
    cum = np.array(res["cumulative_energy"])
    k = np.arange(1, len(s) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.semilogy(k, np.maximum(s / s[0], 1e-16), "o-", color=io.BLUE, markersize=5, markeredgecolor=io.SURFACE)
    a1.set_xlabel("indice du mode"); a1.set_ylabel("σ_i / σ_1")
    a1.set_title("Valeurs singulières")
    a2.plot(k, 100 * cum, "o-", color=io.ORANGE, markersize=5, markeredgecolor=io.SURFACE)
    for frac, key in ((90, "k90"), (99, "k99")):
        a2.axhline(frac, color=io.INK2, lw=0.8, ls="--")
        a2.annotate(f"{frac} % : {res[key]} modes", (len(k), frac), ha="right", va="bottom", fontsize=8.5, color=io.INK2)
    a2.set_xlabel("nombre de modes"); a2.set_ylabel("énergie cumulée (%)")
    a2.set_title("Énergie capturée"); a2.set_ylim(0, 102)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_pod_spectrum.png"), dpi=150); plt.close(fig)

    if modes:
        plane = io.Plane(xyz, 2, src[2])
        fig, axs = plt.subplots(1, len(modes), figsize=(4.3 * len(modes), 3.9), squeeze=False)
        for i, (ax, phi) in enumerate(zip(axs[0], modes)):
            g = plane.extract(phi)
            v = float(np.percentile(np.abs(g[np.isfinite(g)]), 99.5)) or 1.0
            ax.pcolormesh(plane.uh, plane.uv, g, cmap="seismic", vmin=-v, vmax=v, shading="nearest", rasterized=True)
            ax.set_aspect("equal"); ax.grid(False)
            ax.set_title(f"mode {i + 1} ({100 * res['energy'][i]:.1f} % de l'énergie)", fontsize=9.5)
            ax.set_xlabel(f"{io.Plane.NAMES[plane.h]} (m)")
        axs[0][0].set_ylabel(f"{io.Plane.NAMES[plane.v]} (m)")
        fig.suptitle(plane.label(), x=0.01, ha="left", fontsize=9, color=io.INK2)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_pod_modes.png"), dpi=150); plt.close(fig)


def fig_kmeans(plt, out, labels, info, curves, times, xyz, src):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    k = info["k"]
    plane = io.Plane(xyz, 2, src[2])
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.2, 1, 0.8]})
    g = plane.extract(labels.astype(np.float32))
    a1.pcolormesh(plane.uh, plane.uv, g, cmap=ListedColormap(CAT[:k]), vmin=-0.5, vmax=k - 0.5,
                  shading="nearest", rasterized=True)
    a1.set_aspect("equal"); a1.grid(False)
    a1.set_xlabel(f"{io.Plane.NAMES[plane.h]} (m)"); a1.set_ylabel(f"{io.Plane.NAMES[plane.v]} (m)")
    a1.set_title(f"Régions k-means (k = {k}) — {plane.label()}", fontsize=10)
    a1.legend(handles=[Patch(color=CAT[j], label=f"région {j + 1} ({100 * info['size_fraction'][j]:.1f} %)")
                       for j in range(k)], loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    for j in range(k):
        a2.semilogy(times, np.maximum(curves[j], 1e-30), "o-", color=CAT[j], markersize=3.5,
                    markeredgecolor=io.SURFACE, label=f"région {j + 1}")
    a2.set_xlabel("temps (s)"); a2.set_ylabel("|p| moyen de la région")
    a2.set_title("Signature temporelle de chaque région", fontsize=10)
    a2.set_ylim(bottom=max(1e-12, np.min(curves[curves > 0]) if (curves > 0).any() else 1e-12))
    ks = [d["k"] for d in info["scan"]]
    a3.plot(ks, [d["silhouette"] for d in info["scan"]], "o-", color=io.BLUE, markeredgecolor=io.SURFACE)
    a3.axvline(k, color=io.INK2, ls="--", lw=0.8)
    a3.set_xlabel("k"); a3.set_ylabel("silhouette moyenne"); a3.set_title("Choix de k", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_kmeans.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_kmeans_maps(plt, out, labels, maps, dt, xyz, src, info):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    max_abs, t_first, t_peak, m_run = maps
    k = info["k"]
    plane = io.Plane(xyz, 2, src[2])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    g = plane.extract(labels.astype(np.float32))
    axs[0].pcolormesh(plane.uh, plane.uv, g, cmap=ListedColormap(CAT[:k]), vmin=-0.5, vmax=k - 0.5,
                      shading="nearest", rasterized=True)
    axs[0].set_title(f"k-means sur les cartes (k = {k})", fontsize=10)
    axs[0].legend(handles=[Patch(color=CAT[j], label=f"région {j + 1} ({100 * info['sizes'][j] / len(labels):.1f} %)")
                           for j in range(k)], loc="lower left", fontsize=7.5)
    tf = np.where(t_first < 0, np.nan, t_first * dt).astype(np.float32)
    im = axs[1].pcolormesh(plane.uh, plane.uv, plane.extract(tf), cmap="viridis", shading="nearest", rasterized=True)
    axs[1].set_title("carte des temps de première arrivée (s)", fontsize=10)
    fig.colorbar(im, ax=axs[1], fraction=0.046)
    la = np.log10(np.maximum(max_abs.astype(np.float64), 1e-300)).astype(np.float32)
    im = axs[2].pcolormesh(plane.uh, plane.uv, plane.extract(la), cmap="viridis",
                           vmin=np.log10(m_run) - 6, vmax=np.log10(m_run), shading="nearest", rasterized=True)
    axs[2].set_title("carte de l'amplitude maximale (log10 |p|)", fontsize=10)
    fig.colorbar(im, ax=axs[2], fraction=0.046)
    for a in axs:
        a.set_aspect("equal"); a.grid(False)
        a.set_xlabel(f"{io.Plane.NAMES[plane.h]} (m)")
    axs[0].set_ylabel(f"{io.Plane.NAMES[plane.v]} (m)")
    fig.suptitle(plane.label(), x=0.01, ha="left", fontsize=9, color=io.INK2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_kmeans_maps.png"), dpi=150); plt.close(fig)


def fig_velocity(plt, out, vs, dist, t_pick, fit, vsnap, c_true):
    panels = int(vs is not None) + int(vsnap is not None)
    if panels == 0:
        return
    fig, axs = plt.subplots(1, panels, figsize=(5.6 * panels, 4.2), squeeze=False)
    ax = axs[0]
    i = 0
    if vs is not None:
        a = ax[i]; i += 1
        dd = np.linspace(0, dist.max() * 1.03, 50)
        a.plot(dist, t_pick, "o", color=io.BLUE, markeredgecolor=io.SURFACE, label="arrivées pointées")
        a.plot(dd, fit["intercept"] + fit["slope"] * dd, color=io.ORANGE,
               label=f"ajustement : c = {vs['c_estimated']:.0f} ± {vs['c_stderr']:.0f} m/s")
        a.set_xlabel("distance à la source (m)"); a.set_ylabel("temps d'arrivée (s)")
        a.set_title("Sismos : arrivée vs distance"); a.legend(loc="upper left")
    if vsnap is not None:
        a = ax[i]
        a.plot(vsnap["t"], vsnap["front_radius"], "o", color=io.BLUE, markeredgecolor=io.SURFACE, label="crête de |p|")
        tt = np.linspace(min(vsnap["t"]), max(vsnap["t"]), 20)
        a.plot(tt, vsnap["fit_intercept"] + vsnap["c_estimated"] * tt, color=io.ORANGE,
               label=f"ajustement : c = {vsnap['c_estimated']:.0f} ± {vsnap['c_stderr']:.0f} m/s")
        a.set_xlabel("temps (s)"); a.set_ylabel("rayon de la crête (m)")
        a.set_title("Snapshots : rayon de la crête vs temps"); a.legend(loc="upper left")
    if c_true:
        fig.text(0.01, 0.01, f"vitesse du modèle : {c_true:g} m/s", fontsize=8.5, color=io.INK2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_velocity.png"), dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snap-dir", required=True)
    ap.add_argument("--sismo-dir")
    ap.add_argument("--out", default="analyse_adhoc")
    ap.add_argument("--dt", type=float, default=0.0, help="pas de temps (défaut : snapshots_meta.json)")
    ap.add_argument("--src", type=float, nargs=3, default=[1010.0, 1010.0, 1010.0], metavar=("X", "Y", "Z"))
    ap.add_argument("--c-model", type=float, default=1500.0, help="vitesse du modèle, pour comparaison (m/s)")
    ap.add_argument("--stride", type=int, default=1, help="ne garde qu'un snapshot sur N")
    ap.add_argument("--k", type=int, default=0, help="nombre de régions k-means (0 : choisi par silhouette)")
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--kmeans-sample", type=int, default=100_000, help="nœuds utilisés pour l'apprentissage")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arrival-rel", type=float, default=1e-3,
                    help="première arrivée : |p| >= arrival_rel * max global |p| vu jusque-là")
    ap.add_argument("--maps-k", type=int, default=3, help="k du k-means sur les cartes (comparaison in-situ)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    probe = io.Probe("ml")
    plt = io.setup_plot()
    rng = np.random.default_rng(args.seed)

    X, iters, dt, xyz = load_snapshots(args, probe)
    times = iters * dt
    print(f"{len(iters)} snapshots x {X.shape[1]} nœuds")
    results = {"n_snapshots": int(len(iters)), "n_nodes": int(X.shape[1]), "dt": dt, "seed": args.seed}

    with probe.timer("compute"):
        results["pod"], modes = pod(X)
    print(f"POD : 90 % de l'énergie en {results['pod']['k90']} modes, 99 % en {results['pod']['k99']} "
          f"(sur {len(iters)} snapshots)")

    with probe.timer("compute"):
        labels, info, curves = kmeans_regions(X, args, rng)
    results["kmeans"] = info
    print(f"k-means : k = {info['k']}, tailles {[round(f, 3) for f in info['size_fraction']]}")

    with probe.timer("compute"):
        mp = node_maps(X, iters, args.arrival_rel)
        Fm = map_features(*mp, dt, int(iters[-1]))
        labels_m, info_m = kmeans_on_maps(Fm, args.maps_k, rng)
    results["kmeans_maps"] = info_m
    results["arrival_rel"] = args.arrival_rel
    results["maps_last_iteration"] = int(iters[-1])
    labels_m.astype(np.int8).tofile(os.path.join(args.out, "kmeans_maps_labels.bin"))
    print(f"k-means sur cartes : k = {info_m['k']}, tailles {[round(x / len(labels_m), 3) for x in info_m['sizes']]}")

    with probe.timer("compute"):
        vsnap = velocity_from_snapshots(X, iters, dt, xyz, args.src)
    results["velocity_snapshots"] = {k: v for k, v in vsnap.items() if k not in ("t", "front_radius")} if vsnap else None
    vs = dist = t_pick = fit = None
    if args.sismo_dir:
        data, sdt, coords = io.load_sismos(args.sismo_dir, probe)
        with probe.timer("compute"):
            vs, dist, t_pick, fit = velocity_from_sismos(data, sdt, coords, args.src)
            sv = np.linalg.svd(data.astype(np.float64), compute_uv=False)
            en = np.cumsum(sv ** 2) / (sv ** 2).sum()
        vs["svd_k99"] = int(np.searchsorted(en, 0.99) + 1)
        vs["svd_singular_values"] = sv.tolist()
        results["velocity_sismos"] = vs
        print(f"vitesse (sismos) : {vs['c_estimated']:.0f} ± {vs['c_stderr']:.0f} m/s ; "
              f"SVD des sismos : 99 % en {vs['svd_k99']} modes sur {len(sv)}")
    if vsnap:
        print(f"vitesse (snapshots) : {vsnap['c_estimated']:.0f} ± {vsnap['c_stderr']:.0f} m/s "
              f"({vsnap['n_snapshots_used']} snapshots)")
    else:
        print("vitesse (snapshots) : pas assez de snapshots avec le front à l'intérieur du domaine (≥ 3 requis)")
    results["c_model"] = args.c_model

    with probe.timer("plot"):
        fig_pod(plt, args.out, results["pod"], modes, xyz, args.src)
        fig_kmeans(plt, args.out, labels, info, curves, times, xyz, args.src)
        fig_velocity(plt, args.out, vs, dist, t_pick, fit, vsnap, args.c_model)
        fig_kmeans_maps(plt, args.out, labels_m, mp, dt, xyz, args.src, info_m)

    with open(os.path.join(args.out, "ml_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    t = probe.save(args.out)
    print(f"lecture {t['read_s']:.2f} s | calcul {t['compute_s']:.2f} s | tracé {t['plot_s']:.2f} s "
          f"| {t['bytes_read'] / 1e6:.0f} Mo lus")


if __name__ == "__main__":
    main()
