"""Le SMA exploite-t-il les agents ajoutés ? python test_scalabilite.py [--seeds 40]
Même seeds (test), seule la taille d'UNE dimension change ; les autres restent aux
valeurs par défaut de config.EQUIPE_INITIALE. Aucun code d'agent modifié."""
import os
import sys
import math
import argparse
from collections import Counter
from multiprocessing import Pool, cpu_count

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import config as C
from simulation import Simulation

DEFAUT = dict(C.EQUIPE_INITIALE)       # capturé une fois : jamais modifié ensuite

# ---- mesure des doublons : deux camions visant la même case au même tick ----
_c = Counter()
_step = Simulation.step


def _step_trace(self, *a, **k):
    r = _step(self, *a, **k)
    cibles = [cam.cible for cam in self.camions if cam.cible is not None]
    _c["cibles"] += len(cibles)
    _c["doublons"] += len(cibles) - len(set(cibles))
    return r


Simulation.step = _step_trace

DIMENSIONS = {
    "camions":       [2, 3, 5, 8],
    "drones":        [2, 4, 6],
    "ravitailleurs": [1, 2, 3],
}


def _partie(args):
    dim, n, seed = args
    from rl import episode
    C.EQUIPE_INITIALE = {**DEFAUT, dim: n}      # équipe reconstruite à chaque partie
    _c.clear()
    r = episode.jouer(None, seed)
    part_dbl = _c["doublons"] / max(1, _c["cibles"])
    return r["cout"], r["maisons_perdues"], r["eteintes"], part_dbl


def main(nseeds):
    seeds = [1_000_000 + i for i in range(nseeds)]
    print(f"Équipe par défaut : {DEFAUT}")
    verdicts = []
    with Pool(max(1, min(4, cpu_count() - 1))) as pool:
        for dim, valeurs in DIMENSIONS.items():
            print(f"\n== {dim} (les autres agents restent à leur valeur par défaut) ==")
            print(f"{'n':>3} | {'coût':>7} {'maisons':>8} {'catast.':>8} {'éteintes':>9} {'doublons':>9}")
            res = {}
            for n in valeurs:
                a = np.array(pool.map(_partie, [(dim, n, s) for s in seeds], chunksize=1))
                res[n] = a
                print(f"{n:3d} | {a[:, 0].mean():7.1f} {a[:, 1].mean():8.2f} "
                      f"{100 * (a[:, 1] >= 20).mean():7.0f}% {a[:, 2].mean():9.1f} "
                      f"{100 * a[:, 3].mean():8.1f}%", flush=True)
            d = res[valeurs[-1]][:, 0] - res[valeurs[0]][:, 0]
            ic = 1.96 * d.std(ddof=1) / math.sqrt(len(d))
            verdicts.append((dim, d.mean(), ic))
    print("\n" + "=" * 60)
    for dim, m, ic in verdicts:
        if m + ic < 0:
            v = "exploite les agents ajoutés"
        elif m - ic > 0:
            v = "PLUS d'agents = PIRE (défaut à corriger)"
        else:
            v = "pas de gain démontré"
        print(f"{dim:14s}: coût {m:+8.1f} ± {ic:5.1f} entre le plus petit et le plus grand effectif -> {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40)
    main(ap.parse_args().seeds)