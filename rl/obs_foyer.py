"""Descripteur d'un foyer pour le cerveau de l'Évaluateur : uniquement la carte CONNUE.

Le prédicteur de feu (CNN) fournit une carte de caractéristiques F (C, T, T) et une carte de
probabilité. Pour un foyer on résume F brut :
   moyenne sur les cases du foyer | moyenne sur son voisinage (rayon R) | maximum sur son voisinage
+ 8 nombres bruts : taille, maisons dans le foyer, intensité, âge de l'info, probabilité maximale
d'une maison du voisinage, probabilité moyenne du voisinage, nombre de maisons du voisinage,
probabilité maximale du voisinage.
Aucune formule de score : le réseau décide à partir de ces entrées.
"""
import numpy as np

import config as C

R_VOISINAGE = 10
N_SCAL = 8


def dim(largeur):
    return 3 * largeur + N_SCAL


def _dilater(m, R):
    """Masque booléen dilaté de R cases (distance de Chebyshev), par sommes cumulées."""
    k = 2 * R + 1
    a = np.pad(m.astype(np.int32), R)
    S = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    box = S[k:, k:] - S[:-k, k:] - S[k:, :-k] + S[:-k, :-k]
    return box > 0


def descripteurs(F, proba, comps, ev):
    """F (C, T, T), proba (T, T), comps : liste d'ensembles de cases (x, y) -> (n, D) float32."""
    Cn, T, _ = F.shape
    out = np.zeros((len(comps), dim(Cn)), np.float32)
    ttl = float(C.EVAL["TTL_ZONE"])
    maisons = [h for h in ev.maisons
               if ev.terrain[h[1], h[0]] == 2 and h not in ev.zones_prioritaires]
    for i, comp in enumerate(comps):
        xs = np.fromiter((c[0] for c in comp), int, len(comp))
        ys = np.fromiter((c[1] for c in comp), int, len(comp))
        m = np.zeros((T, T), bool)
        m[ys, xs] = True
        v = _dilater(m, R_VOISINAGE)
        Fc = F[:, m]
        Fv = F[:, v]
        zs = [ev.zones_prioritaires[c] for c in comp]
        n = len(comp)
        mv = [h for h in maisons if v[h[1], h[0]]]
        pm = max((float(proba[h[1], h[0]]) for h in mv), default=0.0)
        out[i, :Cn] = Fc.mean(1)
        out[i, Cn:2 * Cn] = Fv.mean(1)
        out[i, 2 * Cn:3 * Cn] = Fv.max(1)
        out[i, 3 * Cn:] = (
            np.log1p(n) / 5.0,
            sum(1 for z in zs if z["type"] == "MAISON") / 5.0,
            sum(z["intensite"] for z in zs) / n / 100.0,
            sum(ev.tick - z["vu"] for z in zs) / n / ttl,
            pm,
            float(proba[v].mean()),
            len(mv) / 10.0,
            float(proba[v].max()))
    return out
