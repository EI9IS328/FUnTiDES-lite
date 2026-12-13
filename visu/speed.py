import numpy as np
import json
import math
import sys
import os

def speed(sismo_file, source=(1010, 1010, 1010), rel=0.05):
    meta = json.load(open(os.path.join(os.path.dirname(os.path.abspath(sismo_file)), "sismos_meta.json")))
    data = np.fromfile(sismo_file, dtype=np.float32).reshape(meta["shape"])
    d = np.array([math.dist(source, c) for c in meta["receivers"]])
    a = np.abs(data)
    t = np.argmax(a > rel * a.max(axis=1, keepdims=True), axis=1) * meta["dt"]
    if len(np.unique(d.round(3))) < 3:
        sys.exit(f"Il faut au moins 3 récepteurs à des distances différentes (ici {len(d)})")
    slope, t0 = np.polyfit(d, t, 1)
    print(f"c = {1 / slope:.1f} m/s, t0 = {t0:.4f} s ({len(d)} récepteurs)")
        

if __name__  == "__main__":
    speed(sys.argv[1])
