"""Entraînement supervisé du prédicteur de feu (BCE sur étiquettes souples, cases masquées).

  python -m rl.entrainer_evaluateur --train rl/donnees/eval_a.npz rl/donnees/eval_b.npz \
         --val rl/donnees/eval_val.npz --epochs 10
Test rapide du code : --train rl/donnees/essai.npz --val rl/donnees/essai.npz --epochs 3

Augmentation : les 8 symétries du carré (rotations + miroir). La physique du feu y est invariante
si le vent est transformé avec la carte (canaux 11 et 12), ce que fait symetrie().
La validation sert à choisir l'époque ; le jeu de TEST (seeds 7000000+) n'est utilisé qu'à la fin.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from rl.cerveau_evaluateur import PredicteurFeu, charger_donnees


def symetrie(X, Y, M, k, miroir):
    """Même symétrie pour tout le lot. X (B,C,T,T) ; Y, M (B,T,T)."""
    if miroir:
        X, Y, M = X.flip(-1), Y.flip(-1), M.flip(-1)
        X = X.clone()
        X[:, 11] = -X[:, 11]                       # vent x change de signe
    if k:
        X = torch.rot90(X, k, (2, 3)).clone()
        Y = torch.rot90(Y, k, (1, 2))
        M = torch.rot90(M, k, (1, 2))
        for _ in range(k):                         # (vx, vy) -> (vy, -vx) à chaque quart de tour
            a, b = X[:, 11].clone(), X[:, 12].clone()
            X[:, 11], X[:, 12] = b, -a
    return X, Y, M


def perte(logits, Y, M):
    bce = F.binary_cross_entropy_with_logits(logits, Y, reduction="none")
    return (bce * M).sum() / M.sum().clamp(min=1.0)


@torch.no_grad()
def valider(modele, D, lot=256):
    modele.eval()
    s_bce = s_br = s_n = 0.0
    for i in range(0, len(D["X"]), lot):
        X = torch.from_numpy(D["X"][i:i + lot].astype(np.float32))
        Y = torch.from_numpy(D["Y"][i:i + lot].astype(np.float32))
        M = torch.from_numpy(D["M"][i:i + lot].astype(np.float32))
        lg = modele(X)
        s_bce += float((F.binary_cross_entropy_with_logits(lg, Y, reduction="none") * M).sum())
        s_br += float((((torch.sigmoid(lg) - Y) ** 2) * M).sum())
        s_n += float(M.sum())
    return s_bce / max(s_n, 1.0), s_br / max(s_n, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--largeur", type=int, default=32)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sans-augmentation", action="store_true")
    ap.add_argument("--sortie", default="rl/modeles/evaluateur_cnn.pt")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    tr, va = charger_donnees(a.train), charger_donnees([a.val])
    n = len(tr["X"])
    print(f"entraînement : {n} exemples ({len(np.unique(tr['seed']))} parties) | "
          f"validation : {len(va['X'])} exemples ({len(np.unique(va['seed']))} parties)")
    if set(np.unique(tr["seed"])) & set(np.unique(va["seed"])):
        print("ATTENTION : des seeds sont communes à l'entraînement et à la validation")

    modele = PredicteurFeu(a.largeur)
    opt = torch.optim.Adam(modele.parameters(), lr=a.lr)
    pas_par_epoque = (n + a.batch - 1) // a.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * pas_par_epoque)

    p = va["Y"][va["M"]].astype(np.float64).mean()
    ref = -(p * np.log(p + 1e-9) + (1 - p) * np.log(1 - p + 1e-9))
    print(f"référence « fréquence moyenne constante » : BCE {ref:.4f}, Brier {p * (1 - p):.4f}")

    meilleur, t0 = 1e9, time.time()
    for ep in range(1, a.epochs + 1):
        modele.train()
        perm = rng.permutation(n)
        somme, nb = 0.0, 0
        for i in range(0, n, a.batch):
            idx = np.sort(perm[i:i + a.batch])
            X = torch.from_numpy(tr["X"][idx].astype(np.float32))
            Y = torch.from_numpy(tr["Y"][idx].astype(np.float32))
            M = torch.from_numpy(tr["M"][idx].astype(np.float32))
            if not a.sans_augmentation:
                X, Y, M = symetrie(X, Y, M, int(rng.integers(4)), bool(rng.integers(2)))
            loss = perte(modele(X), Y, M)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            somme += float(loss)
            nb += 1
        v_bce, v_br = valider(modele, va)
        marque = ""
        if v_bce < meilleur:
            meilleur = v_bce
            modele.sauver(a.sortie)
            marque = "  <- sauvegardé"
        print(f"époque {ep:2d} | perte train {somme / nb:.4f} | val BCE {v_bce:.4f} "
              f"Brier {v_br:.4f} | {time.time() - t0:.0f}s{marque}")
    print(f"\nmeilleure val BCE {meilleur:.4f} (référence constante {ref:.4f}) -> {a.sortie}")


if __name__ == "__main__":
    main()
