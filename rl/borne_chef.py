"""Test de BORNE SUPÉRIEURE sur l'appel d'offres du Chef : y a-t-il de la marge par rapport aux règles ?

Principe : en cours de partie (Chef à règles), on copie l'état du simulateur. Sur cette copie, on rejoue
H ticks avec plusieurs variantes de la décision « appel d'offres » (le simulateur est le professeur) :
   regles  : décision d'origine
   plus1   : un camion de plus par appel
   moins1  : un camion de moins par appel
   seuil0  : appel même sous le seuil de score (dès qu'il manque des camions)
   premier : appel seulement pour le foyer de plus haut score
Anti-biais : la variante « meilleure » est CHOISIE sur un premier jeu d'aléas, puis MESURÉE sur d'autres
aléas (sinon le meilleur de plusieurs essais bruités paraît toujours meilleur que les règles).

Lecture : gain = coût(règles) - coût(variante) sur l'horizon, positif = la variante fait mieux.
  - gain du « meilleur choisi à l'avance » nettement > 0 (> 2 erreurs-types) : la marge existe.
  - gain proche de 0 : les règles sont déjà proches de ce que cette décision permet.
Un résultat nul ne prouve pas l'absence de marge ailleurs (autres décisions, autres agents).

  python -m rl.borne_chef --parties 40
Seeds : 18000000+. À lancer depuis la racine du projet, sans autre calcul en parallèle.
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

import config as C
from simulation import Simulation
from rl import episode
from rl.agent_chef import PolitiqueChef
from rl.agent_drone import PolitiqueDroneRL

VARIANTES = ["regles", "plus1", "moins1", "seuil0", "premier"]


class PolitiqueChefVariante:
    """Chef à règles dont la décision d'appel d'offres est modifiée (acceptation des offres : règles)."""

    def __init__(self, nom):
        self.nom = nom

    def cfp_pret(self):
        return True

    def choisir(self, chef, fid, m, valides):
        return [o["agent"] for o in valides[:m["n"]]]

    def decider_cfp(self, chef, cands):
        d = PolitiqueChef._regles_cfp(chef, cands)
        if self.nom == "plus1":
            return {f: (min(4, n + 1) if n > 0 else 0) for f, n in d.items()}
        if self.nom == "moins1":
            return {f: (max(1, n - 1) if n > 0 else 0) for f, n in d.items()}
        if self.nom == "seuil0":
            return {f: max(0, i["besoin"] - len(chef.agents_assignes.get(f, ())))
                    for f, i in cands}
        if self.nom == "premier":
            return {f: (n if k == 0 else 0) for k, (f, n) in enumerate(d.items())}
        return d


def valeur(sim):
    """Coût du moment : cases brûlées + cases encore en feu + 8 x maisons perdues."""
    s = sim.stats()
    return s["cases_brulees"] + s["feu_cases"] + 8.0 * (s["maisons_initiales"] - s["maisons_restantes"])


def _rollout(snap, variante, graine, H):
    s = copy.deepcopy(snap)
    s.chef.cerveau = PolitiqueChefVariante(variante)
    s.env.rng = np.random.default_rng(graine)
    for _ in range(H):
        s.step()
    return valeur(s)


def _creer(seed, alea, pol_drone):
    sc = episode.tirer_scenario(seed, alea)
    C.SCENARIOS["_train"] = sc["foyers"]
    sim = Simulation(equipe=sc["equipe"], scenario="_train", difficulte=sc["difficulte"],
                     seed=seed, politique_drone=pol_drone,
                     politique_chef=PolitiqueChefVariante("regles"))
    sim.feux_auto_periode = 0
    sim.definir_vent(sc["vent"])
    if sim.env.feu_intensite.sum() == 0:
        sim.env.ajouter_foyer(10, 10, 3)
    return sim, sc


def _init():
    torch.set_num_threads(1)


def _partie(arg):
    seed, drone, alea, n_points, pas, H, r_sel, r_eval = arg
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
            g_sel = [base + 1 + k for k in range(r_sel)]
            g_eval = [base + 11 + k for k in range(r_eval)]
            sel = {v: float(np.mean([_rollout(snap, v, g, H) for g in g_sel])) for v in VARIANTES}
            ev = {v: float(np.mean([_rollout(snap, v, g, H) for g in g_eval])) for v in VARIANTES}
            res.append({"sel": sel, "ev": ev, "marg": ev["regles"] - valeur(snap)})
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


def _se(v):
    v = np.asarray(v, float)
    return v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parties", type=int, default=40)
    ap.add_argument("--debut", type=int, default=18_000_000)
    ap.add_argument("--points", type=int, default=6, help="points de décision par partie")
    ap.add_argument("--pas", type=int, default=15, help="ticks entre deux points")
    ap.add_argument("--horizon", type=int, default=40, help="ticks rejoués par essai")
    ap.add_argument("--r-sel", type=int, default=2, help="aléas pour CHOISIR la meilleure variante")
    ap.add_argument("--r-eval", type=int, default=3, help="aléas neufs pour la MESURER")
    ap.add_argument("--pas-alea", action="store_true")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    taches = [(s, a.drone, not a.pas_alea, a.points, a.pas, a.horizon, a.r_sel, a.r_eval)
              for s in range(a.debut, a.debut + a.parties)]
    jeux, t0 = [], time.time()
    with Pool(a.processus, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_partie, taches), 1):
            if r:
                jeux.append(r)
            if i % 5 == 0 or i == len(taches):
                print(f"  {i}/{len(taches)} parties | {sum(len(j) for j in jeux)} points | "
                      f"{time.time() - t0:.0f}s")

    n_pts = sum(len(j) for j in jeux)
    print(f"\n{len(jeux)} parties, {n_pts} points de décision, horizon {a.horizon} ticks\n")
    marg = [np.mean([p["marg"] for p in j]) for j in jeux]
    print(f"coût marginal moyen des règles sur l'horizon : {np.mean(marg):.1f} (par fenêtre)\n")
    print(f"{'variante':22s}{'gain moyen par fenêtre':>26s}")
    for v in VARIANTES[1:]:
        g = [np.mean([p["ev"]["regles"] - p["ev"][v] for p in j]) for j in jeux]
        print(f"{v:22s}{f'{np.mean(g):+.2f} ± {_se(g):.2f}':>26s}")
    gb, change = [], []
    for j in jeux:
        gains = []
        for p in j:
            b = min(VARIANTES, key=lambda v: p["sel"][v])
            gains.append(p["ev"]["regles"] - p["ev"][b])
            change.append(b != "regles")
        gb.append(np.mean(gains))
    pct = 100.0 * np.mean(gb) / max(1e-9, np.mean(marg))
    print(f"{'meilleur choisi avant':22s}{f'{np.mean(gb):+.2f} ± {_se(gb):.2f}':>26s}"
          f"   (= {pct:+.1f} % du coût marginal ; variante ≠ règles dans {100 * np.mean(change):.0f} % des points)")
    print("\nLecture : gain positif = mieux que les règles. Si |gain| < 2 x erreur-type, rien de démontré.")


if __name__ == "__main__":
    main()