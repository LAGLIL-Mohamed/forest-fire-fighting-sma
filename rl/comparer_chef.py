"""Chef à règles  vs  Chef appris (acceptation des offres), en partie complète.
Tout le reste est en règles (drones : drone_im.pt). Même seed = même scénario, écart apparié.

  python -m rl.comparer_chef --seeds 400 --alea --debut 13000000
Seeds neuves : 13000000+. À lancer depuis la racine du projet, sans autre calcul en parallèle.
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
from rl.agent_chef import PolitiqueChef
from rl.agent_drone import PolitiqueDroneRL


def _init():
    torch.set_num_threads(1)


def _jouer(arg):
    chef, drone, seed, alea = arg
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    pc = PolitiqueChef.charger(chef) if chef else None
    r = episode.jouer(pd, seed, alea_equipe=alea, politique_chef=pc)
    return r["cout"], r["maisons_perdues"], r["cases_brulees"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--debut", type=int, default=13_000_000)
    ap.add_argument("--alea", action="store_true", help="équipes de tailles variées")
    ap.add_argument("--chef", default="rl/modeles/chef_im.pt")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    seeds = list(range(a.debut, a.debut + a.seeds))
    res, t0 = {}, time.time()
    with Pool(a.processus, initializer=_init) as pool:
        for nom, chef in (("règles", None), ("chef appris", a.chef)):
            res[nom] = np.array(pool.map(_jouer, [(chef, a.drone, s, a.alea) for s in seeds]))
            print(f"{nom} : {len(seeds)} parties en {time.time() - t0:.0f}s")
    stats_comparaison.afficher(res, "chef appris", seeds, a.alea)


if __name__ == "__main__":
    main()
