"""Évaluation HORS LIGNE du prédicteur de feu, sur des seeds jamais utilisées.

  python -m rl.eval_evaluateur --donnees rl/donnees/eval_val.npz --modele rl/modeles/evaluateur_cnn.pt
(test final : --donnees rl/donnees/eval_test.npz, seeds 7000000+, à ne lancer qu'une fois)

Compare, sur « cette case brûle-t-elle dans l'horizon ? » (étiquette >= 0,5) :
  - le CNN ;
  - un prédicteur trivial : -distance au feu connu le plus proche ;
  - pour les MAISONS : le risque des règles de l'Évaluateur (proximité x alignement avec le vent),
    en variante par maison (max sur toutes les cases en feu connues, donc généreuse pour les règles)
    et avec la liste COMPLÈTE des maisons (carte connue), pour une comparaison équitable.
Écarts sur les maisons : erreur-type par bootstrap sur les PARTIES (pas sur les cases).
"""
import argparse

import numpy as np

import config as C
from rl.cerveau_evaluateur import PredicteurFeu, charger_donnees


def auc(score, pos):
    pos = np.asarray(pos, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ordre = np.argsort(score, kind="mergesort")
    s = score[ordre]
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    fin = np.cumsum(cnt)
    rang_moy = (fin - cnt + 1 + fin) / 2.0
    rangs = np.empty(len(s))
    rangs[ordre] = rang_moy[inv]
    return float((rangs[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", required=True)
    ap.add_argument("--modele", default="rl/modeles/evaluateur_cnn.pt")
    ap.add_argument("--bootstrap", type=int, default=200)
    a = ap.parse_args()

    D = charger_donnees([a.donnees])
    X, Y, M, seed = D["X"], D["Y"].astype(np.float32), D["M"], D["seed"]
    n, T = len(X), X.shape[-1]
    P = PredicteurFeu.charger(a.modele).predire(X)
    yy, xx = np.mgrid[0:T, 0:T]
    R, B = C.EVAL["RAYON_MENACE"], C.EVAL["MENACE_BASE"]
    print(f"{n} exemples, {len(np.unique(seed))} parties")

    dist = np.full((n, T, T), float(T), np.float32)
    h_jeu, h_cnn, h_reg, h_y = [], [], [], []
    for i in range(n):
        ys, xs = np.nonzero(X[i, 2] > 0.5)
        if len(ys):
            dist[i] = np.min(np.maximum(np.abs(yy[..., None] - ys), np.abs(xx[..., None] - xs)), axis=-1)
        hy, hx = np.nonzero((X[i, 3] > 0.5) & M[i])
        if len(hy) == 0:
            continue
        if len(ys):
            dx = hx[:, None] - xs[None, :]
            dy = hy[:, None] - ys[None, :]
            dch = np.maximum(np.abs(dx), np.abs(dy))
            nrm = np.hypot(dx, dy)
            nrm[nrm == 0] = 1.0
            wx, wy = float(X[i, 11, 0, 0]), float(X[i, 12, 0, 0])      # vent x force
            align = np.maximum(0.0, (dx * wx + dy * wy) / nrm)
            r = (1.0 - dch / R) * (B + (1.0 - B) * align)
            r[(dch == 0) | (dch > R)] = 0.0
            r_h = r.max(1)
        else:
            r_h = np.zeros(len(hy))
        h_jeu.append(np.full(len(hy), seed[i]))
        h_cnn.append(P[i, hy, hx])
        h_reg.append(r_h)
        h_y.append(Y[i, hy, hx])

    # ---------------- toutes les cases inflammables pas encore en feu ----------------
    p, y = P[M].astype(np.float64), Y[M].astype(np.float64)
    eps = 1e-6
    pc = np.clip(p, eps, 1 - eps)
    bce = float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean())
    brier = float(((p - y) ** 2).mean())
    m = y.mean()
    bce0 = float(-(m * np.log(m + 1e-9) + (1 - m) * np.log(1 - m + 1e-9)))
    pos = y >= 0.5
    print(f"\nTOUTES LES CASES ({int(M.sum())} cases, {pos.mean() * 100:.2f} % brûlent) :")
    print(f"  BCE   CNN {bce:.4f}  | constante {bce0:.4f}")
    print(f"  Brier CNN {brier:.4f}  | constante {m * (1 - m):.4f}")
    print(f"  AUC   CNN {auc(p, pos):.3f}  | distance au feu {auc(-dist[M].astype(np.float64), pos):.3f}")

    print("\n  calibration (probabilité prédite -> fréquence observée) :")
    bornes = [0, 0.01, 0.03, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0001]
    for lo, hi in zip(bornes[:-1], bornes[1:]):
        s = (p >= lo) & (p < hi)
        if s.sum():
            print(f"    [{lo:.2f},{min(hi, 1):.2f}) : {int(s.sum()):8d} cases | prédit {p[s].mean():.3f} | observé {y[s].mean():.3f}")

    # ---------------- maisons ----------------
    if not h_jeu:
        print("\nAucune maison exposée dans ces données.")
        return
    jeu, sc, sr, hy_ = (np.concatenate(v) for v in (h_jeu, h_cnn, h_reg, h_y))
    posh = hy_ >= 0.5
    print(f"\nMAISONS ({len(jeu)} cas maison x instant, {int(posh.sum())} positifs = brûlent dans l'horizon) :")
    a_cnn, a_reg = auc(sc, posh), auc(sr, posh)
    print(f"  AUC CNN {a_cnn:.3f}  | risque des règles {a_reg:.3f}")
    jeux = np.unique(jeu)
    par_jeu = {g: np.nonzero(jeu == g)[0] for g in jeux}
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(a.bootstrap):
        idx = np.concatenate([par_jeu[g] for g in rng.choice(jeux, len(jeux))])
        d = auc(sc[idx], posh[idx]) - auc(sr[idx], posh[idx])
        if not np.isnan(d):
            diffs.append(d)
    if diffs:
        se = float(np.std(diffs, ddof=1))
        print(f"  écart AUC (CNN - règles) : {a_cnn - a_reg:+.3f} ± {se:.3f} (bootstrap sur {len(jeux)} parties)")
        print("  Lecture : si |écart| < 2 x erreur-type, la différence n'est pas démontrée.")


if __name__ == "__main__":
    main()
