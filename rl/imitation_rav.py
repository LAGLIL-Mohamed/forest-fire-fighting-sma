"""Étape 1 (ravitailleur) : imitation des trois règles.
  - quoi faire en attente (rien / servir / lac)
  - quel camion servir dans la file (règle distance - 0.2 x attente)
  - combien remplir avant de quitter le lac (rester / partir)

  python -m rl.imitation_rav --parties 300 --epochs 30
À lancer depuis la racine du projet, avant rl.ppo_rav.
Le modèle imité sert de point de départ au PPO (et d'ancrage pour ne pas dériver).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import time
from multiprocessing import Pool, cpu_count

import numpy as np
import torch
import torch.nn.functional as Fn

from rl import episode
from rl.agent_rav import PolitiqueRavRL
from rl.agent_drone import PolitiqueDroneRL
from rl.cerveau_rav import CerveauRav
from rl.obs import K_MAX
from rl.obs_rav import N_GR, N_RC, N_RD, N_RP

NOM_OPTIONS = ("rien", "servir", "lac")
NOM_OPTIONS_LAC = ("rester", "partir")


def _init():
    torch.set_num_threads(1)


def _drone(chemin):
    return PolitiqueDroneRL.charger(chemin) if chemin and os.path.exists(chemin) else None


def _collecter(arg):
    seed, drone = arg
    pol = PolitiqueRavRL(mode="regles", trace=True)
    episode.jouer(_drone(drone), seed, politique_ravitailleur=pol)
    return pol.trace


def _cout(arg):
    seed, drone, modele = arg
    pol = PolitiqueRavRL.charger(modele) if modele else None
    return episode.jouer(_drone(drone), seed, politique_ravitailleur=pol)["cout"]


def tenseurs(trace, kind, n_desc):
    items = [t for t in trace if t.get("kind", "attente") == kind]
    n = len(items)
    X = np.zeros((n, K_MAX, n_desc), np.float32)
    M = np.zeros((n, K_MAX), bool)
    G = np.zeros((n, N_GR), np.float32)
    A = np.zeros(n, np.int64)
    for i, t in enumerate(items):
        k = len(t["X"])
        X[i, :k], M[i, :k], G[i], A[i] = t["X"], True, t["G"], t["a"]
    return [torch.from_numpy(v) for v in (X, G, M, A)]


def entrainer_tete(tete, data, epochs, nom, lr=1e-3, batch=256):
    X, G, M, A = data
    n = len(A)
    if n < 50:
        print(f"{nom} : trop peu de décisions ({n}), rien à apprendre")
        return
    perm = torch.randperm(n)
    nv = max(1, n // 10)
    val, tr = perm[:nv], perm[nv:]
    opt = torch.optim.Adam(tete.parameters(), lr=lr)
    for ep in range(1, epochs + 1):
        tete.train()
        p = tr[torch.randperm(len(tr))]
        for i in range(0, len(p), batch):
            ix = p[i:i + batch]
            loss = Fn.cross_entropy(tete(X[ix], G[ix], M[ix]), A[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % 5 == 0 or ep == epochs:
            tete.eval()
            with torch.no_grad():
                ok = tete(X[val], G[val], M[val]).argmax(1) == A[val]
            print(f"{nom:8s} epoch {ep:3d} | loss {loss.item():.3f} | accord "
                  f"{100 * ok.float().mean().item():.1f}%  ({n} décisions)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parties", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--val-seeds", type=int, default=20)
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    ap.add_argument("--sortie", default="rl/modeles/rav_im.pt")
    a = ap.parse_args()

    torch.manual_seed(0)
    t0 = time.time()
    seeds = list(range(100_000, 100_000 + a.parties))
    with Pool(a.processus, initializer=_init) as pool:
        traces = pool.map(_collecter, [(s, a.drone) for s in seeds])
        trace = [t for tr in traces for t in tr]
        n_att = sum(1 for t in trace if t.get("kind", "attente") == "attente")
        n_lac = sum(1 for t in trace if t.get("kind") == "lac")
        print(f"{len(trace)} décisions collectées en {time.time() - t0:.0f}s "
              f"(attente {n_att}, camion {len(trace) - n_att - n_lac}, lac {n_lac})")

        datos = tenseurs(trace, "attente", N_RP)
        A = datos[3]
        for j, nom in enumerate(NOM_OPTIONS):
            if len(A):
                print(f"  option {nom:7s} : {100 * (A == j).float().mean().item():5.1f}% des décisions")

        lac = tenseurs(trace, "lac", N_RD)
        if len(lac[3]):
            for j, nom in enumerate(NOM_OPTIONS_LAC):
                print(f"  lac {nom:7s} : {100 * (lac[3] == j).float().mean().item():5.1f}% "
                      f"des décisions")

        cerveau = CerveauRav()
        entrainer_tete(cerveau.action, datos, a.epochs, "attente")
        entrainer_tete(cerveau.camion, tenseurs(trace, "camion", N_RC), a.epochs, "camion")
        entrainer_tete(cerveau.lac, lac, a.epochs, "lac")
        PolitiqueRavRL(cerveau).sauver(a.sortie)
        print("modèle sauvegardé :", a.sortie)

        vs = [5_000_000 + i for i in range(a.val_seeds)]
        reg = float(np.mean(pool.map(_cout, [(s, a.drone, None) for s in vs])))
        rav = float(np.mean(pool.map(_cout, [(s, a.drone, a.sortie) for s in vs])))
        print(f"coût moyen validation : règles {reg:.1f} | ravitailleur imité {rav:.1f}")


if __name__ == "__main__":
    main()