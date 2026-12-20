"""Vérifie que le comportement des RÈGLES n'a pas changé (après modification du drone / de l'Évaluateur).

Rejoue des seeds dont le coût est dans le cache rl/modeles/base_drone_im*.csv (drones drone_im.pt,
camions en règles) et compare au coût mis en cache. L'écart attendu est exactement 0.

  python -m rl.verif_regles --n 30
  python -m rl.verif_regles --n 30 --alea
À lancer depuis la racine du projet, sans autre calcul en parallèle.

Limite : si le cache date d'une version plus ancienne des règles, un écart peut venir de là
et pas des dernières modifications ; dans ce cas, régénérer le cache (supprimer le csv) et
refaire la vérification sur un état de code connu.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import time
from multiprocessing import Pool, cpu_count

import numpy as np

from rl import episode


def _init():
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def _jouer(arg):
    drone, seed, alea = arg
    pd = None
    if drone and os.path.exists(drone):
        from rl.agent_drone import PolitiqueDroneRL
        pd = PolitiqueDroneRL.charger(drone)
    return episode.jouer(pd, seed, alea_equipe=alea, politique_camion=None)["cout"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="nombre de seeds rejouées")
    ap.add_argument("--alea", action="store_true", help="cache des équipes de tailles variées")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    nom = os.path.splitext(os.path.basename(a.drone))[0]
    cache = f"rl/modeles/base_{nom}{'_alea' if a.alea else ''}.csv"
    if not os.path.exists(cache):
        print(f"cache introuvable : {cache}")
        return
    with open(cache, encoding="utf-8") as f:
        ref = {int(l[0]): float(l[1]) for l in list(csv.reader(f))[1:]}
    seeds = sorted(ref)
    pas = np.linspace(0, len(seeds) - 1, min(a.n, len(seeds))).round().astype(int)
    choix = [seeds[i] for i in sorted(set(pas))]

    print(f"cache {cache} : {len(ref)} seeds ; on en rejoue {len(choix)}")
    t0 = time.time()
    with Pool(a.processus, initializer=_init) as pool:
        couts = pool.map(_jouer, [(a.drone, s, a.alea) for s in choix])
    print(f"{len(choix)} parties en {time.time() - t0:.0f}s\n")

    diffs = np.array([c - ref[s] for s, c in zip(choix, couts)])
    mauvais = [(s, ref[s], c) for s, c in zip(choix, couts) if abs(c - ref[s]) > 1e-6]
    for s, r, c in mauvais[:10]:
        print(f"  seed {s} : cache {r:.3f} | rejoué {c:.3f} | écart {c - r:+.3f}")
    print(f"seeds différentes : {len(mauvais)} / {len(choix)} | écart max {np.abs(diffs).max():.6f}")
    if mauvais:
        print("-> ÉCART : le comportement des règles a changé (ou le cache est ancien). "
              "Ne rien comparer en jeu avant d'avoir compris pourquoi.")
    else:
        print("-> OK : coûts identiques au cache, les règles n'ont pas bougé.")


if __name__ == "__main__":
    main()
