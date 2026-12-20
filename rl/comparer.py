"""Comparaison sur des seeds JAMAIS utilisées (ni imitation 100000+, ni PPO 200000+, ni validation 5000000+) :
règles  vs  camions imités  vs  camions PPO. Les drones jouent avec drone_im.pt dans les 3 cas.

  python -m rl.comparer --seeds 150 --processus 3
À lancer depuis la racine du projet, sans autre calcul en parallèle.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import time
from multiprocessing import Pool, cpu_count

import numpy as np
import torch

from rl import episode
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
    ap.add_argument("--seeds", type=int, default=150)
    ap.add_argument("--debut", type=int, default=1_000_000)
    ap.add_argument("--alea", action="store_true", help="conditions décalées : équipes de tailles variées")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--imite", default="rl/modeles/camion_im.pt")
    ap.add_argument("--ppo", default="rl/modeles/camion_ppo.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    seeds = list(range(a.debut, a.debut + a.seeds))
    variantes = [("règles", None), ("camions imités", a.imite), ("camions PPO", a.ppo)]
    res = {}
    t0 = time.time()
    with Pool(a.processus, initializer=_init) as pool:
        for nom, chemin in variantes:
            res[nom] = np.array(pool.map(_jouer, [(chemin, a.drone, s, a.alea) for s in seeds]))
            print(f"{nom} : {len(seeds)} parties en {time.time() - t0:.0f}s")

    base = res["règles"]
    pires = np.argsort(-base[:, 0])[:max(1, len(seeds) // 5)]       # 20 % des pires parties (règles)
    print(f"\n{len(seeds)} seeds {a.debut}..{a.debut + a.seeds - 1} | écart = variante - règles "
          f"(négatif = mieux), apparié par seed\n")
    print(f"{'':16s}{'coût moy':>10s}{'écart':>16s}{'20% pires':>16s}{'maisons':>9s}"
          f"{'brûlées':>9s}{'catastrophes':>14s}")
    for nom, _ in variantes:
        r = res[nom]
        d = r[:, 0] - base[:, 0]
        se = d.std(ddof=1) / np.sqrt(len(d)) if nom != "règles" else 0.0
        dp = d[pires]
        sep = dp.std(ddof=1) / np.sqrt(len(dp)) if nom != "règles" else 0.0
        cata = 100.0 * float((r[:, 1] >= 20).mean())
        ecart = "-" if nom == "règles" else f"{d.mean():+.1f} ± {se:.1f}"
        ecart_p = "-" if nom == "règles" else f"{dp.mean():+.1f} ± {sep:.1f}"
        print(f"{nom:16s}{r[:, 0].mean():10.1f}{ecart:>16s}{ecart_p:>16s}"
              f"{r[:, 1].mean():9.2f}{r[:, 2].mean():9.1f}{cata:13.1f}%")
    print("\nLecture : si |écart| < 2 x erreur-type, la différence n'est pas démontrée.")


if __name__ == "__main__":
    main()