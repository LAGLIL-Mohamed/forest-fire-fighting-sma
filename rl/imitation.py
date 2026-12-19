"""Étape 1 : pré-entraînement par imitation des règles d'origine.

On fait jouer les drones avec leurs règles, on enregistre (observation, choix), puis on
entraîne le cerveau à reproduire ces choix (apprentissage supervisé). Le PPO partira de là.

  python -m rl.imitation --parties 300 --epochs 30 --processus 3
À lancer depuis la racine du projet.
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
from rl.cerveau import Cerveau
from rl.agent_drone import PolitiqueDroneRL
from rl.obs import N_G, N_C, N_E, K_MAX

NB_DESC = {"cible": N_C, "explo": N_E}


# ------------------------------------------------------------------ workers
def _init():
    torch.set_num_threads(1)


def _collecter(seed):
    pol = PolitiqueDroneRL(mode="regles", trace=True)
    episode.jouer(pol, seed)
    return pol.trace


def _cout_regles(seed):
    return episode.jouer(None, seed)["cout"]


def _cout_cerveau(arg):
    sd, seed = arg
    c = Cerveau()
    c.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()})
    return episode.jouer(PolitiqueDroneRL(c, mode="argmax"), seed)["cout"]


# ------------------------------------------------------------------ données
def tenseurs(trace, kind):
    items = [t for t in trace if t["kind"] == kind]
    n, nd = len(items), NB_DESC[kind]
    X = np.zeros((n, K_MAX, nd), np.float32)
    M = np.zeros((n, K_MAX), bool)
    G = np.zeros((n, N_G), np.float32)
    A = np.zeros(n, np.int64)
    for i, t in enumerate(items):
        k = len(t["X"])
        X[i, :k], M[i, :k], G[i], A[i] = t["X"], True, t["G"], t["a"]
    return [torch.from_numpy(v) for v in (X, G, M, A)]


def entrainer_tete(cerveau, kind, data, epochs, lr=1e-3, batch=256):
    X, G, M, A = data
    n = len(A)
    if n < 50:
        print(f"[{kind}] trop peu de décisions ({n}), tête ignorée")
        return
    perm = torch.randperm(n)
    nv = max(1, n // 10)
    val, tr = perm[:nv], perm[nv:]
    tete = cerveau.tete(kind)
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
                acc = (tete(X[val], G[val], M[val]).argmax(1) == A[val]).float().mean().item()
            print(f"[{kind}] epoch {ep:3d} | loss {loss.item():.3f} | "
                  f"accord avec les règles (validation) {100 * acc:.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parties", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--val-seeds", type=int, default=20)
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    ap.add_argument("--sortie", default="rl/modeles/drone_im.pt")
    a = ap.parse_args()

    torch.manual_seed(0)
    t0 = time.time()
    with Pool(a.processus, initializer=_init) as pool:
        traces = pool.map(_collecter, range(100_000, 100_000 + a.parties))
        trace = [t for tr in traces for t in tr]
        print(f"{len(trace)} décisions collectées en {time.time() - t0:.0f}s")

        cerveau = Cerveau()
        for kind in ("cible", "explo"):
            entrainer_tete(cerveau, kind, tenseurs(trace, kind), a.epochs)
        PolitiqueDroneRL(cerveau).sauver(a.sortie)
        print("modèle sauvegardé :", a.sortie)

        vs = [5_000_000 + i for i in range(a.val_seeds)]
        sd = {k: v.numpy().copy() for k, v in cerveau.state_dict().items()}
        reg = float(np.mean(pool.map(_cout_regles, vs)))
        cer = float(np.mean(pool.map(_cout_cerveau, [(sd, s) for s in vs])))
        print(f"coût moyen validation : règles {reg:.1f} | cerveau imité {cer:.1f}")


if __name__ == "__main__":
    main()
