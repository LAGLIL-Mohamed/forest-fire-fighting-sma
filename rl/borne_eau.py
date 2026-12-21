"""Borne sur la LOGISTIQUE DE L'EAU (décisions du camion et du ravitailleur) : y a-t-il de la marge ?

Même principe que rl.borne_chef : en cours de partie (tout en règles), on copie l'état du simulateur et on
rejoue H ticks sur la copie en décalant UN seuil de décision. Variantes fixées à l'avance (aucun choix du
« meilleur »), mêmes aléas pour toutes (comparaison appariée).

  camion       anticipe+/-  : seuil d'eau pour aller recharger tant qu'on a des feux connus (40 -> 60 / 25)
  camion       reprise+/-   : eau requise pour reprendre la mission après recharge (60 -> 85 / 35)
  camion       direct+/-    : temps max pour préférer base/lac à l'attente d'un ravitailleur (12 -> 25 / 5)
  ravitailleur anticipe+/-  : niveau d'eau d'un camion à partir duquel il anticipe sa venue (35 -> 60 / 20)

Lecture : gain = coût(règles) - coût(variante) sur l'horizon, positif = la variante fait mieux.
Huit variantes sont testées : un écart isolé de 2 erreurs-types peut être dû au hasard (viser 3).

  python -m rl.borne_eau --parties 40
Seeds : 20000000+. À lancer depuis la racine du projet, sans autre calcul en parallèle.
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

import agents.camion as AC
import agents.ravitailleur as AR
from rl import episode
from rl.agent_drone import PolitiqueDroneRL
from rl.borne_chef import _creer, valeur, _se, _init

MODULES = {"camion": AC, "rav": AR}
VARIANTES = {
    "regles": [],
    "cam anticipe+": [("camion", "SEUIL_EAU_ANTICIPE", 60.0)],
    "cam anticipe-": [("camion", "SEUIL_EAU_ANTICIPE", 25.0)],
    "cam reprise+": [("camion", "SEUIL_REPRISE_MISSION", 85.0)],
    "cam reprise-": [("camion", "SEUIL_REPRISE_MISSION", 35.0)],
    "cam direct+": [("camion", "TEMPS_DIRECT_MAX", 25)],
    "cam direct-": [("camion", "TEMPS_DIRECT_MAX", 5)],
    "rav anticipe+": [("rav", "NIVEAU_ANTICIPATION", 60.0)],
    "rav anticipe-": [("rav", "NIVEAU_ANTICIPATION", 20.0)],
}


def _rollout(snap, variante, graine, H):
    sauve = []
    for mod, attr, val in VARIANTES[variante]:
        m = MODULES[mod]
        sauve.append((m, attr, getattr(m, attr)))
        setattr(m, attr, val)
    try:
        s = copy.deepcopy(snap)
        s.env.rng = np.random.default_rng(graine)
        for _ in range(H):
            s.step()
        return valeur(s)
    finally:
        for m, attr, ancien in sauve:
            setattr(m, attr, ancien)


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
    ap.add_argument("--debut", type=int, default=20_000_000)
    ap.add_argument("--points", type=int, default=6)
    ap.add_argument("--pas", type=int, default=15)
    ap.add_argument("--horizon", type=int, default=40)
    ap.add_argument("--reps", type=int, default=3, help="aléas par variante (les mêmes pour toutes)")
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
    print(f"{'variante':16s}{'gain moyen par fenêtre':>26s}{'en % du coût marginal':>26s}   verdict")
    for v in list(VARIANTES)[1:]:
        g = [np.mean([p["ev"]["regles"] - p["ev"][v] for p in j]) for j in jeux]
        m, se = float(np.mean(g)), float(_se(g))
        verdict = "mieux (>3 σ)" if m > 3 * se else ("pire (>3 σ)" if m < -3 * se else "-")
        print(f"{v:16s}{f'{m:+.2f} ± {se:.2f}':>26s}{100 * m / max(1e-9, marg):>25.1f}%   {verdict}")
    print("\nLecture : gain positif = mieux que les règles. Écart sous 3 erreurs-types : rien de démontré.")


if __name__ == "__main__":
    main()
