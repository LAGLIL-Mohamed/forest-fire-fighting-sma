"""Imitation des règles par le Chef : acceptation des offres (étape 1 : il doit ÉGALER les règles).

1) fait jouer des parties (Chef à règles) et enregistre, à chaque appel d'offres où il y a plus d'offres
   valides que de places, les offres, le contexte et les gagnants choisis par les règles ;
2) entraîne la tête à attention à reproduire ces choix (vraisemblance de Plackett-Luce).

  python -m rl.imitation_chef --parties 400 --val-parties 100
Seeds : entraînement 900000+, validation 950000+. Données mises en cache dans rl/donnees/.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import math
import time
from multiprocessing import Pool, cpu_count

import numpy as np
import torch
import torch.nn.functional as Fn

from rl import episode
from rl.agent_chef import PolitiqueChef
from rl.agent_drone import PolitiqueDroneRL
from rl.cerveau_chef import CerveauChef
from rl.obs_chef import N_OF, N_GF, K_MAX

NMAX = 4          # MAX_CAMIONS_FOYER


def _init():
    torch.set_num_threads(1)


def _partie(arg):
    seed, drone = arg
    pol = PolitiqueChef(mode="regles", trace=True)
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    episode.jouer(pd, seed, alea_equipe=True, politique_chef=pol)
    return [(t["X"], t["G"], min(t["n"], NMAX)) for t in pol.trace if t["kind"] == "offre"]


def collecter(debut, n, drone, processus):
    cache = f"rl/donnees/chef_{debut}_{n}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        print(f"cache {cache} : {len(z['G'])} décisions")
        return z["X"], z["M"], z["G"], z["N"]
    t0, items = time.time(), []
    with Pool(processus, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_partie, [(s, drone) for s in range(debut, debut + n)]), 1):
            items += r
            if i % 20 == 0 or i == n:
                print(f"  {i}/{n} parties | {len(items)} décisions | {time.time() - t0:.0f}s")
    N = len(items)
    X = np.zeros((N, K_MAX, N_OF), np.float32)
    M = np.zeros((N, K_MAX), bool)
    G = np.zeros((N, N_GF), np.float32)
    nn_ = np.zeros(N, np.int64)
    for i, (x, g, k) in enumerate(items):
        X[i, :len(x)], M[i, :len(x)], G[i], nn_[i] = x, True, g, k
    os.makedirs("rl/donnees", exist_ok=True)
    np.savez_compressed(cache, X=X, M=M, G=G, N=nn_)
    return X, M, G, nn_


def perte(net, X, M, G, N):
    """Plackett-Luce : les règles ont pris les offres 0..n-1 (déjà triées par les règles)."""
    lg = net.offres(X, G, M)
    rem = M.clone()
    idx = torch.arange(len(X))
    total, nb = 0.0, 0
    for k in range(NMAX):
        v = N > k
        if not v.any():
            break
        cible = torch.full((len(X),), k, dtype=torch.long)
        total = total + Fn.cross_entropy(lg.masked_fill(~rem, -1e9)[v], cible[v], reduction="sum")
        nb += int(v.sum())
        rem[idx[v], k] = False
    return total / max(1, nb), lg


def metriques(lg, M, N):
    ok1 = (lg.argmax(1) == 0).float().mean().item()
    ens = []
    for i in range(len(lg)):
        n = int(N[i])
        top = set(lg[i].argsort(descending=True)[:n].tolist())
        ens.append(top == set(range(n)))
    hasard = np.mean([1.0 / math.comb(int(M[i].sum()), int(N[i])) for i in range(len(lg))])
    return ok1, float(np.mean(ens)), float(hasard)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debut", type=int, default=900_000)
    ap.add_argument("--parties", type=int, default=400)
    ap.add_argument("--val-debut", type=int, default=950_000)
    ap.add_argument("--val-parties", type=int, default=100)
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--sortie", default="rl/modeles/chef_im.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    tr = collecter(a.debut, a.parties, a.drone, a.processus)
    va = collecter(a.val_debut, a.val_parties, a.drone, a.processus)
    Xt, Mt, Gt, Nt = map(torch.from_numpy, tr)
    Xv, Mv, Gv, Nv = map(torch.from_numpy, va)
    print(f"entraînement : {len(Gt)} décisions | validation : {len(Gv)} décisions")

    torch.manual_seed(0)
    net = CerveauChef()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    meilleur, etat = 1e9, None
    for ep in range(1, a.epochs + 1):
        net.train()
        perm = torch.randperm(len(Gt))
        for i in range(0, len(perm), 128):
            j = perm[i:i + 128]
            opt.zero_grad()
            perte(net, Xt[j], Mt[j], Gt[j], Nt[j])[0].backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = float(perte(net, Xv, Mv, Gv, Nv)[0])
        if pv < meilleur:
            meilleur, etat = pv, {k: v.clone() for k, v in net.state_dict().items()}
        if ep % 10 == 0 or ep == 1:
            print(f"époque {ep:3d} | perte val {pv:.4f}{'  <- meilleur' if pv == meilleur else ''}")
    net.load_state_dict(etat)
    net.eval()
    with torch.no_grad():
        lg = net.offres(Xv, Gv, Mv)
    ok1, ens, hasard = metriques(lg, Mv, Nv)
    print("\nFidélité aux règles (validation) :")
    print(f"  1re offre identique : {ok1:.3f}")
    print(f"  ensemble de gagnants identique : {ens:.3f} (au hasard : {hasard:.3f})")
    PolitiqueChef(net, cfp_actif=False).sauver(a.sortie)
    print(f"\n-> {a.sortie}")


if __name__ == "__main__":
    main()