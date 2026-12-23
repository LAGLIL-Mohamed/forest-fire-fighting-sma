"""Mesure finale du ravitailleur appris contre les règles, mêmes seeds, écart apparié.

  python -m rl.test_rav --seeds 400 --alea
À lancer depuis la racine du projet. Seeds 21000000+. Modèle par défaut : rl/modeles/rav_im.pt.
Colonnes en plus : eau livrée, eau utile, eau perdue, ticks passés par les camions à
attendre de l'eau, eau moyenne au départ du lac.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import time
from multiprocessing import Pool, cpu_count

import numpy as np
import torch

from rl import episode, stats_comparaison
from rl.agent_rav import PolitiqueRavRL
from rl.agent_drone import PolitiqueDroneRL

EXTRA = ("eau livrée", "eau utile", "eau perdue", "attente camions", "eau départ lac")


def _init():
    torch.set_num_threads(1)


def _jouer(arg):
    modele, drone, seed, alea = arg
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    pr = PolitiqueRavRL.charger(modele) if modele else None
    r = episode.jouer(pd, seed, alea_equipe=alea, politique_ravitailleur=pr)
    return (r["cout"], r["maisons_perdues"], r["cases_brulees"], r["eau_livree"],
            r["eau_utile"], r["eau_perdue"], r["attente_eau"], r["eau_depart_lac"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--debut", type=int, default=21_000_000)
    ap.add_argument("--alea", action="store_true", help="équipes de tailles variées")
    ap.add_argument("--modele", default="rl/modeles/rav_im.pt")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    seeds = list(range(a.debut, a.debut + a.seeds))
    res, t0 = {}, time.time()
    with Pool(a.processus, initializer=_init) as pool:
        for nom, modele in [("règles", None), ("ravitailleur appris", a.modele)]:
            res[nom] = np.array(pool.map(_jouer, [(modele, a.drone, s, a.alea) for s in seeds]))
            print(f"{nom} : {len(seeds)} parties en {time.time() - t0:.0f}s")

    stats_comparaison.afficher({k: v[:, :3] for k, v in res.items()},
                               "ravitailleur appris", seeds, a.alea)

    base, r = res["règles"], res["ravitailleur appris"]
    print(f"\n{'':24s}{'moyenne':>10s}{'écart':>18s}")
    for j, nom in enumerate(EXTRA):
        d = r[:, 3 + j] - base[:, 3 + j]
        se = d.std(ddof=1) / np.sqrt(len(d))
        print(f"{nom:24s}{r[:, 3 + j].mean():10.1f}{f'{d.mean():+.1f} ± {se:.1f}':>18s}")


if __name__ == "__main__":
    main()