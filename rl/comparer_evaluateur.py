"""Évaluateur à règles  vs  Évaluateur appris (cerveau : prédicteur + têtes de décision),
en partie complète. Tout le reste est identique (drones drone_im.pt, camions : règles ou --camion).
Même seed = même scénario ; écart apparié par seed.

  python -m rl.comparer_evaluateur --seeds 400 --alea --debut 10000000
Seeds neuves : 10000000+ (déjà lues : 8000000+ et 9000000+ pour l'ancien essai CNN).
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


def _ligne(nom, r, base, pires, avec_ecart):
    d = r[:, 0] - base[:, 0]
    dp = d[pires]
    dm = r[:, 1] - base[:, 1]
    se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
    ecart = f"{d.mean():+.1f} ± {se(d):.1f}" if avec_ecart else "-"
    ecart_p = f"{dp.mean():+.1f} ± {se(dp):.1f}" if avec_ecart else "-"
    ecart_m = f"{dm.mean():+.2f} ± {se(dm):.2f}" if avec_ecart else "-"
    cata = 100.0 * float((r[:, 1] >= 20).mean())
    print(f"{nom:18s}{r[:, 0].mean():9.1f}{ecart:>15s}{ecart_p:>15s}{r[:, 1].mean():8.2f}"
          f"{ecart_m:>15s}{r[:, 2].mean():8.1f}{cata:9.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--debut", type=int, default=10_000_000)
    ap.add_argument("--alea", action="store_true", help="équipes de tailles variées")
    ap.add_argument("--appris", default="rl/modeles/evaluateur_foyers.pt")
    ap.add_argument("--predicteur", default="rl/modeles/evaluateur_cnn.pt")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--camion", default=None, help="camions RL (défaut : règles)")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    seeds = list(range(a.debut, a.debut + a.seeds))
    variantes = [("règles", None), ("évaluateur appris", a.appris)]
    res, t0 = {}, time.time()
    with Pool(a.processus, initializer=_init) as pool:
        for nom, tetes in variantes:
            res[nom] = np.array(pool.map(
                _jouer, [(tetes, a.predicteur, a.drone, a.camion, s, a.alea) for s in seeds]))
            print(f"{nom} : {len(seeds)} parties en {time.time() - t0:.0f}s")

    base = res["règles"]
    pires = np.argsort(-base[:, 0])[:max(1, len(seeds) // 5)]
    print(f"\n{len(seeds)} seeds {a.debut}..{a.debut + a.seeds - 1} | écart = variante - règles "
          f"(négatif = mieux), apparié par seed\n")
    print(f"{'':18s}{'coût moy':>9s}{'écart coût':>15s}{'20% pires':>15s}{'maisons':>8s}"
          f"{'écart maisons':>15s}{'brûlées':>8s}{'catastr.':>10s}")
    _ligne("règles", base, base, pires, False)
    _ligne("évaluateur appris", res["évaluateur appris"], base, pires, True)
    print("\nLecture : si |écart| < 2 x erreur-type, la différence n'est pas démontrée.")


if __name__ == "__main__":
    main()