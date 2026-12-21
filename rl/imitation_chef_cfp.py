"""Imitation des règles par le Chef : APPEL D'OFFRES (lancer ou non, combien de camions).

Part du Chef qui accepte déjà les offres (rl/modeles/chef_im.pt, gelé), ajoute et entraîne la tête « cfp ».
1) parties avec le Chef à règles : à chaque tick, pour chaque foyer candidat (contraintes de protocole
   satisfaites), on enregistre ses descripteurs et la décision des règles ;
2) la tête à attention apprend à reproduire ces décisions.

  python -m rl.imitation_chef_cfp --parties 400 --val-parties 100
Seeds : entraînement 700000+, validation 750000+. Données mises en cache dans rl/donnees/.
Sortie : rl/modeles/chef_cfp_im.pt (têtes « offres » + « cfp »).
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
from rl.agent_chef import PolitiqueChef
from rl.agent_drone import PolitiqueDroneRL
from rl.obs_chef import N_DF, N_GG, K_F


def _init():
    torch.set_num_threads(1)


def _partie(arg):
    seed, drone = arg
    pol = PolitiqueChef(mode="regles", trace=True)
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    episode.jouer(pd, seed, alea_equipe=True, politique_chef=pol)
    return [(t["X"], t["G"], t["launch"], t["n"]) for t in pol.trace if t["kind"] == "cfp"]


def collecter(debut, n, drone, processus):
    cache = f"rl/donnees/chefcfp_{debut}_{n}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        print(f"cache {cache} : {len(z['G'])} instants")
        return z["X"], z["M"], z["G"], z["L"], z["N"]
    t0, items = time.time(), []
    with Pool(processus, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_partie, [(s, drone) for s in range(debut, debut + n)]), 1):
            items += r
            if i % 20 == 0 or i == n:
                print(f"  {i}/{n} parties | {len(items)} instants | {time.time() - t0:.0f}s")
    N = len(items)
    X = np.zeros((N, K_F, N_DF), np.float32)
    M = np.zeros((N, K_F), bool)
    G = np.zeros((N, N_GG), np.float32)
    L = np.zeros((N, K_F), np.float32)
    Nb = np.zeros((N, K_F), np.int64)
    for i, (x, g, la, nb) in enumerate(items):
        k = len(x)
        X[i, :k], M[i, :k], G[i], L[i, :k], Nb[i, :k] = x, True, g, la, nb
    os.makedirs("rl/donnees", exist_ok=True)
    np.savez_compressed(cache, X=X, M=M, G=G, L=L, N=Nb)
    return X, M, G, L, Nb


def perte(tete, X, M, G, L, N):
    o = tete(X, G, M)
    bce = Fn.binary_cross_entropy_with_logits(o[..., 0][M], L[M])
    lan = M & (L > 0.5)
    ce = Fn.cross_entropy(o[..., 1:5][lan], (N[lan] - 1).clamp(0, 3)) if lan.any() else 0.0
    return bce + ce, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debut", type=int, default=700_000)
    ap.add_argument("--parties", type=int, default=400)
    ap.add_argument("--val-debut", type=int, default=750_000)
    ap.add_argument("--val-parties", type=int, default=100)
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--depart", default="rl/modeles/chef_im.pt", help="Chef qui accepte déjà les offres")
    ap.add_argument("--sortie", default="rl/modeles/chef_cfp_im.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    tr = collecter(a.debut, a.parties, a.drone, a.processus)
    va = collecter(a.val_debut, a.val_parties, a.drone, a.processus)
    Xt, Mt, Gt, Lt, Nt = map(torch.from_numpy, tr)
    Xv, Mv, Gv, Lv, Nv = map(torch.from_numpy, va)
    print(f"entraînement : {len(Gt)} instants ({int(Mt.sum())} décisions, "
          f"{float(Lt[Mt].mean()):.3f} d'appels lancés) | validation : {len(Gv)} instants")

    pol = PolitiqueChef.charger(a.depart)
    pol.cfp_actif = True
    net = pol.cerveau
    torch.manual_seed(0)
    for p in net.offres.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(net.cfp.parameters(), lr=1e-3)
    meilleur, etat = 1e9, None
    for ep in range(1, a.epochs + 1):
        net.train()
        perm = torch.randperm(len(Gt))
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]
            opt.zero_grad()
            perte(net.cfp, Xt[j], Mt[j], Gt[j], Lt[j], Nt[j])[0].backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = float(perte(net.cfp, Xv, Mv, Gv, Lv, Nv)[0])
        if pv < meilleur:
            meilleur, etat = pv, {k: v.clone() for k, v in net.cfp.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(f"époque {ep:3d} | perte val {pv:.4f}{'  <- meilleur' if pv == meilleur else ''}")
    net.cfp.load_state_dict(etat)
    net.eval()

    with torch.no_grad():
        o = net.cfp(Xv, Gv, Mv)
    lancer = (torch.sigmoid(o[..., 0]) > 0.5)
    vrai = Lv > 0.5
    m = Mv
    acc = float((lancer == vrai)[m].float().mean())
    rap = float((lancer & vrai)[m].sum() / vrai[m].sum().clamp(min=1))
    pre = float((lancer & vrai)[m].sum() / lancer[m].sum().clamp(min=1))
    lan = m & vrai
    acc_n = float((o[..., 1:5].argmax(-1)[lan] == (Nv[lan] - 1).clamp(0, 3)).float().mean()) if lan.any() else float("nan")
    inst = float((((lancer == vrai) | ~m).all(1)).float().mean())
    print("\nFidélité aux règles (validation) :")
    print(f"  lancer ou non : exactitude {acc:.3f} | rappel {rap:.3f} | précision {pre:.3f} "
          f"(part d'appels {float(vrai[m].float().mean()):.3f})")
    print(f"  nombre de camions (quand les règles lancent) : exactitude {acc_n:.3f}")
    print(f"  instants entièrement identiques aux règles : {inst:.3f}")
    PolitiqueChef(net, offres_actif=pol.offres_actif, cfp_actif=True).sauver(a.sortie)
    print(f"\n-> {a.sortie}")


if __name__ == "__main__":
    main()
