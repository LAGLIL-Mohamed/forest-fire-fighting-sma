"""Réglage de la défense des maisons : python reglage_defense.py [--seeds 60]
Compare chaque combinaison à une référence sans défense (SEUIL_DEFENSE = 2.0),
sur des seeds d'ENTRAÎNEMENT. Valide ensuite le meilleur réglage avec
evaluation_projet.py (seeds de test 1000000+)."""
import os
import sys
import math
import itertools
import argparse
from multiprocessing import Pool, cpu_count

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

GRILLE = {
    "seuil":   [0.25, 0.4, 0.5],     # agents.camion.SEUIL_DEFENSE
    "jet":     [0.6, 0.9],           # environnement.MOUILLE_PAR_JET
    "largeur": [2, 3],               # agents.camion.LARGEUR_COUPE_FEU
}
OFF = {"seuil": 2.0, "jet": 0.6, "largeur": 2}     # défense désactivée


def _partie(args):
    cfg, seed = args
    import agents.camion as K
    import environnement as E
    from rl import episode
    K.SEUIL_DEFENSE = cfg["seuil"]
    K.LARGEUR_COUPE_FEU = cfg["largeur"]
    E.MOUILLE_PAR_JET = cfg["jet"]
    r = episode.jouer(None, seed)
    return r["cout"], r["maisons_perdues"], r["cases_brulees"], r["eteintes"]


def evaluer(pool, cfg, seeds):
    return np.array(pool.map(_partie, [(cfg, s) for s in seeds], chunksize=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    n = ap.parse_args().seeds
    seeds = list(range(n))
    with Pool(max(1, min(4, cpu_count() - 1))) as pool:
        ref = evaluer(pool, OFF, seeds)
        print(f"Référence sans défense : coût {ref[:, 0].mean():.1f} | "
              f"maisons {ref[:, 1].mean():.2f} | brûlées {ref[:, 2].mean():.0f} "
              f"| catastrophes {100 * (ref[:, 1] >= 20).mean():.0f}%\n")
        print(f"{'seuil':>5} {'jet':>4} {'larg':>4} | {'coût':>6} {'écart vs réf':>16} | "
              f"{'maisons':>7} {'brûlées':>7} {'catast.':>7}")
        lignes = []
        for s, j, l in itertools.product(GRILLE["seuil"], GRILLE["jet"], GRILLE["largeur"]):
            cfg = {"seuil": s, "jet": j, "largeur": l}
            a = evaluer(pool, cfg, seeds)
            d = a[:, 0] - ref[:, 0]
            ic = 1.96 * d.std(ddof=1) / math.sqrt(n)
            lignes.append((d.mean(), ic, cfg, a))
            print(f"{s:5.2f} {j:4.1f} {l:4d} | {a[:, 0].mean():6.1f} {d.mean():+8.1f} ± {ic:5.1f} | "
                  f"{a[:, 1].mean():7.2f} {a[:, 2].mean():7.0f} {100 * (a[:, 1] >= 20).mean():6.0f}%",
                  flush=True)
    lignes.sort(key=lambda x: x[0])
    d, ic, cfg, _ = lignes[0]
    print(f"\nMeilleur réglage : {cfg}  (écart {d:+.1f} ± {ic:.1f})")
    print("Attention : c'est le meilleur de %d essais, donc son gain est optimiste. "
          "Reporte-le dans camion.py / environnement.py puis valide-le avec "
          "evaluation_projet.py --seeds 100." % len(lignes))