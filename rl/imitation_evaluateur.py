"""Imitation des règles par le cerveau de l'Évaluateur (étape 1 : il doit ÉGALER les règles).

1) fait jouer des parties (Évaluateur à règles) et enregistre, pour chaque foyer, le descripteur
   appris (rl/obs_foyer.py) et la décision des règles (score, besoin, risque, alerte) ;
2) entraîne les têtes (rl/cerveau_foyers.py) à reproduire ces décisions ; le prédicteur de feu reste gelé.

  python -m rl.imitation_evaluateur --parties 300 --val-parties 100
Seeds : entraînement 500000+, validation 600000+ (jamais celles du prédicteur 400000+/450000+/7000000+).
Les données sont mises en cache dans rl/donnees/ ; un second lancement ne rejoue pas les parties.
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
from rl.agent_drone import PolitiqueDroneRL
from rl.agent_evaluateur import PolitiqueEvaluateur
from rl.cerveau_evaluateur import PredicteurFeu
from rl.cerveau_foyers import TetesFoyer


def _init():
    torch.set_num_threads(1)


def _partie(arg):
    seed, drone, chemin_pred = arg
    pol = PolitiqueEvaluateur(PredicteurFeu.charger(chemin_pred), None, mode="regles", trace=True)
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    episode.jouer(pd, seed, alea_equipe=True, cerveau_eval=pol)
    tr = pol.trace
    if not tr:
        return None
    return (np.stack([t["d"] for t in tr]),
            np.array([[t["score"], t["besoin"], t["risque"], float(t["alerte"])] for t in tr],
                     np.float32))


def collecter(debut, n, drone, chemin_pred, processus):
    cache = f"rl/donnees/foyers_{debut}_{n}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        print(f"cache {cache} : {len(z['D'])} foyers")
        return z["D"], z["Y"]
    t0, res = time.time(), []
    taches = [(s, drone, chemin_pred) for s in range(debut, debut + n)]
    with Pool(processus, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_partie, taches), 1):
            if r is not None:
                res.append(r)
            if i % 20 == 0 or i == n:
                print(f"  {i}/{n} parties | {sum(len(r[0]) for r in res)} foyers | {time.time() - t0:.0f}s")
    D = np.concatenate([r[0] for r in res])
    Y = np.concatenate([r[1] for r in res])
    os.makedirs("rl/donnees", exist_ok=True)
    np.savez_compressed(cache, D=D, Y=Y)
    return D, Y


def _cibles(Y):
    Y = torch.from_numpy(Y)
    return (torch.log1p(Y[:, 0]), (Y[:, 1].long() - 1).clamp(0, 3), Y[:, 3], Y[:, 2].clamp(0, 1))


def _perte(o, cib):
    s, b, a, r = cib
    return (Fn.mse_loss(o[:, 0], s) + Fn.cross_entropy(o[:, 1:5], b)
            + Fn.binary_cross_entropy_with_logits(o[:, 5], a)
            + Fn.binary_cross_entropy_with_logits(o[:, 6], r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debut", type=int, default=500_000)
    ap.add_argument("--parties", type=int, default=300)
    ap.add_argument("--val-debut", type=int, default=600_000)
    ap.add_argument("--val-parties", type=int, default=100)
    ap.add_argument("--predicteur", default="rl/modeles/evaluateur_cnn.pt")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--sortie", default="rl/modeles/evaluateur_foyers.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    Dtr, Ytr = collecter(a.debut, a.parties, a.drone, a.predicteur, a.processus)
    Dva, Yva = collecter(a.val_debut, a.val_parties, a.drone, a.predicteur, a.processus)
    print(f"entraînement : {len(Dtr)} foyers | validation : {len(Dva)} foyers")

    torch.manual_seed(0)
    net = TetesFoyer(Dtr.shape[1])
    net.mu.copy_(torch.from_numpy(Dtr.mean(0)))
    net.sigma.copy_(torch.from_numpy(Dtr.std(0) + 1e-6))
    Xtr, Xva = torch.from_numpy(Dtr), torch.from_numpy(Dva)
    ctr, cva = _cibles(Ytr), _cibles(Yva)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    meilleur, etat = 1e9, None
    for ep in range(1, a.epochs + 1):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]
            opt.zero_grad()
            _perte(net(Xtr[j]), tuple(c[j] for c in ctr)).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = float(_perte(net(Xva), cva))
        if pv < meilleur:
            meilleur, etat = pv, {k: v.clone() for k, v in net.state_dict().items()}
        if ep % 10 == 0 or ep == 1:
            print(f"époque {ep:3d} | perte val {pv:.4f}{'  <- meilleur' if pv == meilleur else ''}")
    net.load_state_dict(etat)
    net.eval()

    with torch.no_grad():
        o = net(Xva)
    s, b, al, r = cva
    corr = float(np.corrcoef(o[:, 0].numpy(), s.numpy())[0, 1])
    acc_b = float((o[:, 1:5].argmax(1) == b).float().mean())
    maj_b = float(torch.bincount(b).max()) / len(b)
    pa = (torch.sigmoid(o[:, 5]) > 0.5).float()
    acc_a = float((pa == al).float().mean())
    rap = float((pa * al).sum() / al.sum().clamp(min=1))
    pre = float((pa * al).sum() / pa.sum().clamp(min=1))
    mae_r = float((torch.sigmoid(o[:, 6]) - r).abs().mean())
    print("\nFidélité aux règles (validation) :")
    print(f"  score  : corrélation des log-scores {corr:.3f}")
    print(f"  besoin : exactitude {acc_b:.3f} (classe majoritaire {maj_b:.3f})")
    print(f"  alerte : exactitude {acc_a:.3f} | rappel {rap:.3f} | précision {pre:.3f} "
          f"(part d'alertes {float(al.mean()):.3f})")
    print(f"  risque : erreur absolue moyenne {mae_r:.3f}")
    PolitiqueEvaluateur.sauver_tetes(net, a.sortie)
    print(f"\n-> {a.sortie}")


if __name__ == "__main__":
    main()
