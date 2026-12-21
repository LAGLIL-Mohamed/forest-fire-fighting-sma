"""Vérification en PARTIES COMPLÈTES du seuil d'eau des camions (agents/camion.py : SEUIL_EAU_ANTICIPE = 40).

Le test de borne (rl.borne_eau, fenêtres de 40 ticks) suggère qu'un seuil plus bas (25) rapporte environ 1,6 %.
Ici : règles (seuil 40) contre règles avec un seuil décalé, parties entières, mêmes seeds, écart apparié.
Contrôle de la borne, pas une solution IA : l'IA viendra de l'apprentissage de cette décision d'eau.

  python -m rl.test_seuil_eau --seeds 400 --alea --seuils 25
Plusieurs seuils possibles (--seuils 25 15) : chaque seuil testé de plus augmente le risque de faux positif.
Seeds neuves : 21000000+. À lancer sans autre calcul en parallèle.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import time
from multiprocessing import Pool, cpu_count

import numpy as np
import torch

import agents.camion as AC
from rl import episode, stats_comparaison
from rl.agent_drone import PolitiqueDroneRL


def _init():
    torch.set_num_threads(1)


def _jouer(arg):
    seuil, drone, seed, alea = arg
    ancien = AC.SEUIL_EAU_ANTICIPE
    if seuil is not None:
        AC.SEUIL_EAU_ANTICIPE = float(seuil)
    try:
        pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
        r = episode.jouer(pd, seed, alea_equipe=alea)
    finally:
        AC.SEUIL_EAU_ANTICIPE = ancien
    return r["cout"], r["maisons_perdues"], r["cases_brulees"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--debut", type=int, default=21_000_000)
    ap.add_argument("--alea", action="store_true", help="équipes de tailles variées")
    ap.add_argument("--seuils", type=float, nargs="+", default=[25.0])
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    seeds = list(range(a.debut, a.debut + a.seeds))
    res, t0 = {}, time.time()
    with Pool(a.processus, initializer=_init) as pool:
        for nom, seuil in [("règles", None)] + [(f"seuil {s:g}", s) for s in a.seuils]:
            res[nom] = np.array(pool.map(_jouer, [(seuil, a.drone, s, a.alea) for s in seeds]))
            print(f"{nom} : {len(seeds)} parties en {time.time() - t0:.0f}s")
    for s in a.seuils:
        stats_comparaison.afficher(res, f"seuil {s:g}", seeds, a.alea)


if __name__ == "__main__":
    main()
