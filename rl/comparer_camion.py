"""Camions à règles  vs  camions appris (fichier .pt), en partie complète. Drones : drone_im.pt, reste en règles.
Même seed = même scénario ; écart apparié par seed ; tableau commun (rl/stats_comparaison.py).

  python -m rl.comparer_camion --seeds 400 --alea --debut 25000000 --camion rl/modeles/camion_dag.pt (défaut)
Seeds neuves : 25000000+ (ou plus pour un test plus puissant : --seeds 1200). Sans autre calcul en parallèle.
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
from rl.agent_camion import PolitiqueCamionRL
from rl.agent_drone import PolitiqueDroneRL


def _init():
    torch.set_num_threads(1)


def _jouer(arg):
    camion, drone, seed, alea = arg
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    pc = PolitiqueCamionRL.charger(camion) if camion else None
    r = episode.jouer(pd, seed, alea_equipe=alea, politique_camion=pc)
    return r["cout"], r["maisons_perdues"], r["cases_brulees"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--debut", type=int, default=25_000_000)
    ap.add_argument("--alea", action="store_true", help="équipes de tailles variées")
    ap.add_argument("--camion", default="rl/modeles/camion_dag.pt")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    seeds = list(range(a.debut, a.debut + a.seeds))
    res, t0 = {}, time.time()
    with Pool(a.processus, initializer=_init) as pool:
        for nom, cam in (("règles", None), ("camions appris", a.camion)):
            res[nom] = np.array(pool.map(_jouer, [(cam, a.drone, s, a.alea) for s in seeds]))
            print(f"{nom} : {len(seeds)} parties en {time.time() - t0:.0f}s")
    stats_comparaison.afficher(res, "camions appris", seeds, a.alea)


if __name__ == "__main__":
    main()