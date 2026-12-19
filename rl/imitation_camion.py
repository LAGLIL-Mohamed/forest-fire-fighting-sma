"""Étape 1 (camions) : imitation des règles d'origine pour les têtes cible et eau.

  python -m rl.imitation_camion --parties 300 --epochs 30 --processus 3
À lancer depuis la racine du projet. Les drones jouent avec leurs règles.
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
from rl.cerveau_camion import CerveauCamion
from rl.agent_camion import PolitiqueCamionRL
from rl.obs_camion import N_GC, N_CC, N_EAU
from rl.obs import K_MAX

NB_DESC = {"cible": N_CC, "eau": N_EAU}


def _init():
    torch.set_num_threads(1)


def _collecter(seed):
    pol = PolitiqueCamionRL(mode="regles", trace=True)
    episode.jouer(None, seed, politique_camion=pol)
    return pol.trace


def _cout_regles(seed):
    return episode.jouer(None, seed)["cout"]


def _cout_cerveau(arg):
    sd, seed = arg
    c = CerveauCamion()
    c.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()})
    return episode.jouer(None, seed, politique_camion=PolitiqueCamionRL(c))["cout"]


def tenseurs(trace, kind):
    items = [t for t in trace if t["kind"] == kind]
    n, nd = len(items), NB_DESC[kind]
    X = np.zeros((n, K_MAX, nd), np.float32)
    M = np.zeros((n, K_MAX), bool)
    G = np.zeros((n, N_GC), np.float32)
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
    if kind == "eau":
        print(f"[eau] {n} décisions | part où les règles vont recharger : "
              f"{100 * (A != 0).float().mean().item():.1f}%")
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
                ok = tete(X[val], G[val], M[val]).argmax(1) == A[val]
            msg = f"[{kind}] epoch {ep:3d} | loss {loss.item():.3f} | accord (validation) {100 * ok.float().mean().item():.1f}%"
            if kind == "eau" and (A[val] != 0).any():
                msg += f" | sur les recharges {100 * ok[A[val] != 0].float().mean().item():.1f}%"
            print(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parties", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--val-seeds", type=int, default=20)
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    ap.add_argument("--sortie", default="rl/modeles/camion_im.pt")
    a = ap.parse_args()

    torch.manual_seed(0)
    t0 = time.time()
    with Pool(a.processus, initializer=_init) as pool:
        traces = pool.map(_collecter, range(100_000, 100_000 + a.parties))
        trace = [t for tr in traces for t in tr]
        print(f"{len(trace)} décisions collectées en {time.time() - t0:.0f}s")

        cerveau = CerveauCamion()
        for kind in ("cible", "eau"):
            entrainer_tete(cerveau, kind, tenseurs(trace, kind), a.epochs)
        PolitiqueCamionRL(cerveau).sauver(a.sortie)
        print("modèle sauvegardé :", a.sortie)

        vs = [5_000_000 + i for i in range(a.val_seeds)]
        sd = {k: v.numpy().copy() for k, v in cerveau.state_dict().items()}
        reg = float(np.mean(pool.map(_cout_regles, vs)))
        cer = float(np.mean(pool.map(_cout_cerveau, [(sd, s) for s in vs])))
        print(f"coût moyen validation : règles {reg:.1f} | camions imités {cer:.1f}")


if __name__ == "__main__":
    main()
