"""Jeu de données du prédicteur de feu de l'Évaluateur.

Entrée    : ce que l'Évaluateur sait (rl/obs_evaluateur.py) : carte connue + messages des drones.
Étiquette : sur l'environnement RÉEL, N futurs aléatoires SANS intervention des camions ;
            pour chaque case, la fréquence (0..1) à laquelle elle brûle dans l'horizon.
Masque    : cases inflammables, pas encore en feu (les seules où la prédiction a un sens).

L'entrée est partielle et en retard, l'étiquette est la vérité : le réseau apprend à prévoir
malgré l'information incomplète.

  python -m rl.donnees_evaluateur --debut 400000 --parties 100
À lancer depuis la racine du projet. Seeds : entraînement 400000+, validation 450000+, test 7000000+.
Commencer par --parties 20 pour mesurer le temps.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import time
from multiprocessing import Pool, cpu_count

import numpy as np

import config as C
from simulation import Simulation
from rl import episode
from rl.obs_evaluateur import observation, N_CANAUX

HORIZON = 15       # ticks regardés dans le futur
N_FUTURS = 8       # futurs aléatoires par instantané
PAS = 6            # un instantané tous les PAS ticks (multiple de PERIODE_ENVOI)


def _init():
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def _pol_drone(chemin):
    if chemin and os.path.exists(chemin):
        from rl.agent_drone import PolitiqueDroneRL
        return PolitiqueDroneRL.charger(chemin)
    return None


def futurs(env, rng, horizon, n_futurs):
    """Fréquence à laquelle chaque case brûle dans l'horizon (sans intervention) + masque."""
    inflammable = np.isin(env.type_terrain, (1, 2)) & (env.carburant > 0)
    freq = np.zeros(env.type_terrain.shape, np.float32)
    for _ in range(n_futurs):
        e = copy.deepcopy(env)
        e.rng = np.random.default_rng(int(rng.integers(2 ** 31)))
        brule = e.feu_intensite > 0
        for _t in range(horizon):
            e.mettre_a_jour()
            brule |= e.feu_intensite > 0
        freq += brule
    return freq / n_futurs, inflammable & (env.feu_intensite == 0)


def _partie(arg):
    seed, drone, horizon, n_futurs, pas = arg
    rng = np.random.default_rng(seed + 31337)
    sc = episode.tirer_scenario(seed, alea_equipe=True)
    C.SCENARIOS["_train"] = sc["foyers"]
    sim = Simulation(equipe=sc["equipe"], scenario="_train", difficulte=sc["difficulte"],
                     seed=seed, politique_drone=_pol_drone(drone))
    sim.feux_auto_periode = 0
    sim.definir_vent(sc["vent"])
    env = sim.env
    env.pluie = bool(rng.random() < 0.25)                 # la pluie fait partie des conditions
    if env.feu_intensite.sum() == 0:
        env.ajouter_foyer(10, 10, 3)

    departs = sorted(sc["departs_tardifs"])
    t_vent = int(rng.integers(30, 200)) if rng.random() < 0.3 else None
    nouveau_vent = "NSEO"[int(rng.integers(0, 4))]
    X, Y, M, TK = [], [], [], []
    calme = 0
    for t in range(1, episode.MAX_TICKS + 1):
        if departs and t == departs[0]:
            departs.pop(0)
            env.ajouter_feu_aleatoire()
        if t_vent is not None and t == t_vent:
            sim.definir_vent(nouveau_vent)                 # le vent peut tourner en cours de partie
        if rng.random() < 0.01:
            env.pluie = not env.pluie                      # pluie intermittente
        sim.step()

        if t % pas == 0 and sim.evaluateur.zones_prioritaires:
            y, m = futurs(env, rng, horizon, n_futurs)
            if m.any():
                X.append(observation(sim.evaluateur).astype(np.float16))
                Y.append(y.astype(np.float16))
                M.append(m)
                TK.append(t)

        if int((env.feu_intensite > 0).sum()) == 0:
            calme += 1
            if calme >= episode.CALME_REQUIS and not departs:
                break
        else:
            calme = 0

    T = C.TAILLE
    n = len(X)
    return {"X": np.stack(X) if n else np.zeros((0, N_CANAUX, T, T), np.float16),
            "Y": np.stack(Y) if n else np.zeros((0, T, T), np.float16),
            "M": np.stack(M) if n else np.zeros((0, T, T), bool),
            "seed": np.full(n, seed, np.int64), "tick": np.array(TK, np.int32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debut", type=int, default=400_000)
    ap.add_argument("--parties", type=int, default=100)
    ap.add_argument("--sortie", default=None)
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--futurs", type=int, default=N_FUTURS)
    ap.add_argument("--pas", type=int, default=PAS)
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()
    assert a.pas % C.EVAL["PERIODE_ENVOI"] == 0, "--pas doit être un multiple de PERIODE_ENVOI"

    sortie = a.sortie or f"rl/donnees/eval_{a.debut}_{a.parties}.npz"
    os.makedirs(os.path.dirname(sortie) or ".", exist_ok=True)
    taches = [(s, a.drone, a.horizon, a.futurs, a.pas)
              for s in range(a.debut, a.debut + a.parties)]
    res, t0 = [], time.time()
    with Pool(a.processus, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_partie, taches), 1):
            res.append(r)
            if i % 10 == 0 or i == len(taches):
                n = sum(len(x["seed"]) for x in res)
                print(f"{i}/{len(taches)} parties | {n} exemples | {time.time() - t0:.0f}s")

    D = {k: np.concatenate([r[k] for r in res]) for k in ("X", "Y", "M", "seed", "tick")}
    np.savez_compressed(sortie, horizon=a.horizon, futurs=a.futurs, pas=a.pas, **D)
    Y, M = D["Y"].astype(np.float32), D["M"]
    print(f"\n{len(D['seed'])} exemples -> {sortie}")
    if M.any():
        print(f"cases masquées : {int(M.sum())} | fréquence moyenne de brûlure {Y[M].mean():.3f} "
              f"| part > 0,5 : {(Y[M] > 0.5).mean():.3f}")
    print(f"{(time.time() - t0) / max(1, len(taches)):.1f} s par partie (par processus x {a.processus})")


if __name__ == "__main__":
    main()
