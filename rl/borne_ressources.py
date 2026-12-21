"""Borne de RESSOURCES : le système est-il limité par ses décisions ou par ses moyens ?

Même principe que rl.borne_chef : en cours de partie (tout en règles), on copie l'état du simulateur et on
rejoue H ticks sur la copie, mais en changeant les MOYENS au lieu des décisions :
   camion+1 / camion-1 / drone+1 / ravitailleur+1 / tout+1 (les trois)
Les variantes sont fixées à l'avance (aucun choix du « meilleur ») ; mêmes aléas pour toutes (comparaison appariée).

Lecture : gain = coût(règles) - coût(variante) sur l'horizon, positif = la variante fait mieux.
  - un moyen de plus réduit nettement le coût : le système est limité par ses moyens ; les décisions ont peu de marge.
  - un moyen de plus ne change presque rien : le goulot est ailleurs (eau, détection, propagation du feu).

  python -m rl.borne_ressources --parties 40
Seeds : 19000000+. À lancer depuis la racine du projet, sans autre calcul en parallèle.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import time
from multiprocessing import Pool, cpu_count

import numpy as np
import torch

from rl import episode
from rl.agent_drone import PolitiqueDroneRL
from rl.borne_chef import _creer, valeur, _se, _init

VARIANTES = {
    "regles": [],
    "camion+1": [("camions", +1)],
    "camion-1": [("camions", -1)],
    "drone+1": [("drones", +1)],
    "ravitailleur+1": [("ravitailleurs", +1)],
    "tout+1": [("camions", +1), ("drones", +1), ("ravitailleurs", +1)],
}


def _rollout(snap, variante, graine, H):
    s = copy.deepcopy(snap)
    for type_, delta in VARIANTES[variante]:
        s.modifier_equipe(type_, delta)         # refusé si la limite de l'équipe est atteinte
    s.env.rng = np.random.default_rng(graine)
    for _ in range(H):
        s.step()
    return valeur(s)


def _partie(arg):
    seed, drone, alea, n_points, pas, H, reps = arg
    torch.set_num_threads(1)
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    sim, sc = _creer(seed, alea, pd)
    env = sim.env
    departs = sorted(sc["departs_tardifs"])
    points, prochain, calme, res = 0, 0, 0, []
    for t in range(1, episode.MAX_TICKS + 1):
        if departs and t == departs[0]:
            departs.pop(0)
            env.ajouter_feu_aleatoire()
        if points < n_points and t >= prochain and sim.chef.priorites:
            snap = copy.deepcopy(sim)
            base = 10 ** 7 + (seed % 1_000_000) * 100 + points * 10
            graines = [base + 1 + k for k in range(reps)]
            ev = {v: float(np.mean([_rollout(snap, v, g, H) for g in graines])) for v in VARIANTES}
            res.append({"ev": ev, "marg": ev["regles"] - valeur(snap)})
            points += 1
            prochain = t + pas
        sim.step()
        if int((env.feu_intensite > 0).sum()) == 0:
            calme += 1
            if calme >= episode.CALME_REQUIS and not departs:
                break
        else:
            calme = 0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parties", type=int, default=40)
    ap.add_argument("--debut", type=int, default=19_000_000)
    ap.add_argument("--points", type=int, default=6)
    ap.add_argument("--pas", type=int, default=15)
    ap.add_argument("--horizon", type=int, default=40)
    ap.add_argument("--reps", type=int, default=4, help="aléas par variante (les mêmes pour toutes)")
    ap.add_argument("--pas-alea", action="store_true")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    taches = [(s, a.drone, not a.pas_alea, a.points, a.pas, a.horizon, a.reps)
              for s in range(a.debut, a.debut + a.parties)]
    jeux, t0 = [], time.time()
    with Pool(a.processus, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_partie, taches), 1):
            if r:
                jeux.append(r)
            if i % 5 == 0 or i == len(taches):
                print(f"  {i}/{len(taches)} parties | {sum(len(j) for j in jeux)} points | "
                      f"{time.time() - t0:.0f}s")

    print(f"\n{len(jeux)} parties, {sum(len(j) for j in jeux)} points, horizon {a.horizon} ticks\n")
    marg = float(np.mean([np.mean([p["marg"] for p in j]) for j in jeux]))
    print(f"coût marginal moyen des règles sur l'horizon : {marg:.1f} (par fenêtre)\n")
    print(f"{'variante':18s}{'gain moyen par fenêtre':>26s}{'en % du coût marginal':>26s}")
    for v in list(VARIANTES)[1:]:
        g = [np.mean([p["ev"]["regles"] - p["ev"][v] for p in j]) for j in jeux]
        print(f"{v:18s}{f'{np.mean(g):+.2f} ± {_se(g):.2f}':>26s}{100 * np.mean(g) / max(1e-9, marg):>25.1f}%")
    print("\nLecture : gain positif = mieux que les règles. Si |gain| < 2 x erreur-type, rien de démontré.")
    print("Les ressources refusées (équipe au maximum/minimum) laissent la variante identique aux règles.")


if __name__ == "__main__":
    main()
