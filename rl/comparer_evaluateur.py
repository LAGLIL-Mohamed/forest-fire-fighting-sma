"""Évaluateur à règles  vs  Évaluateur appris (cerveau : prédicteur + têtes de décision),
en partie complète. Tout le reste est identique (drones drone_im.pt, camions : règles ou --camion).
Même seed = même scénario ; écart apparié par seed.

  python -m rl.comparer_evaluateur --seeds 400 --alea --debut 14000000
Seeds déjà lues : 8000000+, 9000000+, 10000000+, 12000000+. À lancer sans autre calcul en parallèle.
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
from rl.agent_evaluateur import PolitiqueEvaluateur


def _init():
    torch.set_num_threads(1)


def _jouer(arg):
    tetes, predicteur, drone, camion, seed, alea = arg
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    pc = PolitiqueCamionRL.charger(camion) if camion else None
    pe = PolitiqueEvaluateur.charger(tetes, predicteur) if tetes else None
    r = episode.jouer(pd, seed, alea_equipe=alea, politique_camion=pc, cerveau_eval=pe)
    return r["cout"], r["maisons_perdues"], r["cases_brulees"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--debut", type=int, default=14_000_000)
    ap.add_argument("--alea", action="store_true", help="équipes de tailles variées")
    ap.add_argument("--appris", default="rl/modeles/evaluateur_foyers.pt")
    ap.add_argument("--predicteur", default="rl/modeles/evaluateur_cnn.pt")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--camion", default=None, help="camions RL (défaut : règles)")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    seeds = list(range(a.debut, a.debut + a.seeds))
    res, t0 = {}, time.time()
    with Pool(a.processus, initializer=_init) as pool:
        for nom, tetes in (("règles", None), ("évaluateur appris", a.appris)):
            res[nom] = np.array(pool.map(
                _jouer, [(tetes, a.predicteur, a.drone, a.camion, s, a.alea) for s in seeds]))
            print(f"{nom} : {len(seeds)} parties en {time.time() - t0:.0f}s")
    stats_comparaison.afficher(res, "évaluateur appris", seeds, a.alea)


if __name__ == "__main__":
    main()