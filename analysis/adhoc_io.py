"""Entrées/sorties et sondes de mesure communes aux analyses ad-hoc (TP2).

Les analyses ad-hoc lisent les fichiers écrits par le workflow du TP1 :
    <snap_dir>/nodes.bin, snapshot_<it>.bin, snapshots_meta.json
    <sismo_dir>/sismos.bin, sismos_meta.json
(float32 brut, sans en-tête ; voir les *_meta.json pour les formes).

Chaque script crée un `Probe` : il chronomètre séparément la LECTURE des
fichiers, le CALCUL et le TRACÉ, et compte les octets lus. Ce sont ces temps
qu'il faudra comparer, plus tard, au coût de la même analyse en in-situ (où il
n'y a ni lecture de fichier ni copie disque).

Dépendances : numpy et matplotlib uniquement.
"""
import glob
import json
import os
import platform
import re
import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np

# --- palette des figures (4 premiers emplacements catégoriels, mode clair) ----
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


# ----------------------------------------------------------------------------
# Sondes de mesure
# ----------------------------------------------------------------------------
class Probe:
    """Chronomètres par catégorie ('read', 'compute', 'plot') + octets lus."""

    def __init__(self, name):
        self.name = name
        self.seconds = defaultdict(float)
        self.bytes_read = 0
        self.files_read = 0
        self._t0 = time.perf_counter()

    @contextmanager
    def timer(self, category):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[category] += time.perf_counter() - t

    def save(self, folder):
        d = {
            "script": self.name,
            "read_s": self.seconds["read"],
            "compute_s": self.seconds["compute"],
            "plot_s": self.seconds["plot"],
            "total_s": time.perf_counter() - self._t0,
            "bytes_read": self.bytes_read,
            "files_read": self.files_read,
            "python": platform.python_version(),
            "numpy": np.__version__,
        }
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"timings_{self.name}.json")
        with open(path, "w") as f:
            json.dump(d, f, indent=2)
        return d


# ----------------------------------------------------------------------------
# Lecture des fichiers du workflow ad-hoc
# ----------------------------------------------------------------------------
def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def list_snapshots(folder):
    """[(iteration, chemin)] triés par itération."""
    out = []
    for p in glob.glob(os.path.join(folder, "snapshot_*.bin")):
        m = re.search(r"snapshot_(\d+)\.bin$", p)
        if m:
            out.append((int(m.group(1)), p))
    if not out:
        raise SystemExit(f"Aucun snapshot_*.bin dans {folder}")
    return sorted(out)


def read_snapshot(path, probe, n_nodes=None):
    with probe.timer("read"):
        p = np.fromfile(path, dtype=np.float32)
    probe.bytes_read += p.nbytes
    probe.files_read += 1
    if n_nodes is not None and p.size != n_nodes:
        raise SystemExit(f"{path} : {p.size} valeurs, {n_nodes} attendues")
    return p


def read_nodes(folder, probe):
    path = os.path.join(folder, "nodes.bin")
    if not os.path.exists(path):
        raise SystemExit(f"{path} introuvable (écrit une fois par le programme avec --snapshots)")
    with probe.timer("read"):
        x = np.fromfile(path, dtype=np.float32).reshape(-1, 3)
    probe.bytes_read += x.nbytes
    probe.files_read += 1
    return x


def snapshot_dt(snap_dir, dt_arg):
    """dt : option --dt, sinon snapshots_meta.json, sinon 0.001 (défaut du programme)."""
    if dt_arg:
        return dt_arg
    return float(read_json(os.path.join(snap_dir, "snapshots_meta.json")).get("dt", 0.001))


def load_sismos(folder, probe):
    """-> (données [nb_recepteurs, nb_echantillons] float32, dt, coordonnées [n,3])."""
    meta = read_json(os.path.join(folder, "sismos_meta.json"))
    if not meta:
        raise SystemExit(f"{folder}/sismos_meta.json introuvable ou illisible")
    shape = tuple(meta["shape"])
    with probe.timer("read"):
        data = np.fromfile(os.path.join(folder, meta.get("file", "sismos.bin")),
                           dtype=np.float32).reshape(shape)
    probe.bytes_read += data.nbytes
    probe.files_read += 1
    rc = meta.get("receivers", [])
    coords = np.array([[r[k] for k in ("x", "y", "z")] if isinstance(r, dict) else r
                       for r in rc], dtype=np.float64) if rc else np.zeros((shape[0], 3))
    return data, float(meta["dt"]), coords


# ----------------------------------------------------------------------------
# Grille et plans (nœuds GLL : pas forcément équidistants)
# ----------------------------------------------------------------------------
class Plane:
    """Nœuds d'un plan {axe = valeur}, rangés sur une grille 2D pour l'affichage."""

    NAMES = "xyz"

    def __init__(self, xyz, normal_axis, value):
        n = normal_axis
        h, v = [a for a in range(3) if a != n]
        self.n, self.h, self.v = n, h, v
        cn = np.round(xyz[:, n].astype(np.float64), 3)
        un = np.unique(cn)
        self.value = float(un[np.argmin(np.abs(un - value))])  # plan de nœuds le plus proche
        self.idx = np.where(cn == self.value)[0]
        xh = np.round(xyz[self.idx, h].astype(np.float64), 3)
        xv = np.round(xyz[self.idx, v].astype(np.float64), 3)
        self.uh, self.uv = np.unique(xh), np.unique(xv)
        self.ih, self.iv = np.searchsorted(self.uh, xh), np.searchsorted(self.uv, xv)

    def extract(self, values):
        g = np.full((len(self.uv), len(self.uh)), np.nan, dtype=np.float32)
        g[self.iv, self.ih] = values[self.idx]
        return g

    def label(self):
        return f"plan {self.NAMES[self.n]} = {self.value:g} m"


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 9,
        "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2.0,
    })
    return plt


def write_csv(path, header, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.9g}" if isinstance(v, (float, np.floating)) else v for v in r])
