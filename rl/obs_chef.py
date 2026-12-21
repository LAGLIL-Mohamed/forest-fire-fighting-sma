"""Observation brute du Chef pour l'acceptation des offres (appel d'offres d'un foyer).

Décision : parmi les offres valides reçues pour un foyer (camions libres, non blacklistés),
choisir les n gagnants. Les règles d'origine trient par (coût, -eau, nom).

Descripteur d'une offre (N_OF) : distance, coût annoncé, eau, position du camion (x, y),
distance et décalage (dx, dy) de sa position par rapport au centre du foyer.
Contexte (N_GF) : le foyer (score, taille, intensité, besoin, type, risque, croissance, confiance),
l'état du Chef (camions déjà affectés à ce foyer, nombre d'offres, foyers actifs, besoin total non couvert,
camions occupés) et le temps. Aucune formule de décision : le réseau apprend quoi en faire.
"""
import numpy as np

import config as C

N_OF = 8
N_GF = 15
K_MAX = 64


def desc_offres(chef, fid, valides):
    T = float(C.TAILLE)
    info = chef.priorites.get(fid, {})
    cx, cy = info.get("centre") or (T / 2, T / 2)
    X = np.zeros((min(len(valides), K_MAX), N_OF), np.float32)
    for i, o in enumerate(valides[:K_MAX]):
        px, py = o.get("position") or (cx, cy)
        X[i] = (min(o["distance"] / 25.0, 3.0), min(o["cout"] / 50.0, 4.0), o["eau"] / 100.0,
                px / T, py / T, min(max(abs(px - cx), abs(py - cy)) / 40.0, 2.0),
                (px - cx) / T, (py - cy) / T)
    return X


def contexte_chef(chef, fid, valides):
    info = chef.priorites.get(fid, {})
    taille = max(1, info.get("taille", 1))
    manque = sum(max(0, f["besoin"] - len(chef.agents_assignes.get(g, ())))
                 for g, f in chef.priorites.items())
    return np.array([
        min(info.get("score", 0.0) / 200.0, 3.0),
        np.log1p(taille) / 5.0,
        info.get("intensite", 0.0) / taille / 100.0,
        info.get("besoin", 1) / 4.0,
        len(chef.agents_assignes.get(fid, ())) / 4.0,
        1.0 if info.get("type") == "MAISON" else 0.0,
        float(info.get("risque", 0.0)),
        min(float(info.get("croissance", 0.0)), 1.0),
        float(info.get("confiance", 1.0)),
        len(valides) / 10.0,
        len(chef.priorites) / 10.0,
        manque / 10.0,
        len(chef._occupes()) / 10.0,
        len(chef.missions_actives) / 10.0,
        chef.tick / 300.0], np.float32)


# ---------------------------------------------------------------------------
#  Décision « appel d'offres » : pour chaque foyer candidat, lancer ou non, et combien de camions.
#  Descripteur d'un foyer (N_DF) : score, taille, intensité, besoin, camions déjà affectés, manque,
#  type, risque, croissance, confiance, nombre d'appels déjà lancés, appel resté sans offre,
#  abandons, rang du score parmi les candidats, temps depuis le dernier appel, position.
#  Contexte (N_GG) : état global du Chef.
# ---------------------------------------------------------------------------
N_DF = 17
N_GG = 7
K_F = 20


def desc_cfp(chef, cands):
    """cands : [(fid, info)] triés par score décroissant -> X (K, N_DF), G (N_GG)."""
    T = float(C.TAILLE)
    n = len(cands)
    manque_total = sum(max(0, f["besoin"] - len(chef.agents_assignes.get(g, ())))
                       for g, f in chef.priorites.items())
    X = np.zeros((min(n, K_F), N_DF), np.float32)
    for i, (fid, info) in enumerate(cands[:K_F]):
        taille = max(1, info.get("taille", 1))
        assignes = len(chef.agents_assignes.get(fid, ()))
        cx, cy = info.get("centre") or (T / 2, T / 2)
        X[i] = (min(info.get("score", 0.0) / 200.0, 3.0), np.log1p(taille) / 5.0,
                info.get("intensite", 0.0) / taille / 100.0, info.get("besoin", 1) / 4.0,
                assignes / 4.0, max(-1.0, min(1.0, (info.get("besoin", 1) - assignes) / 4.0)),
                1.0 if info.get("type") == "MAISON" else 0.0, float(info.get("risque", 0.0)),
                min(float(info.get("croissance", 0.0)), 1.0), float(info.get("confiance", 1.0)),
                min(chef.nb_cfp.get(fid, 0), 10) / 5.0, 1.0 if fid in chef._sans_offre else 0.0,
                chef._abandons.get(fid, 0) / 3.0, i / max(1, n - 1),
                min((chef.tick - chef._derniere_cfp.get(fid, -10 ** 6)) / 20.0, 3.0),
                cx / T, cy / T)
    G = np.array([len(chef.priorites) / 10.0, len(chef._occupes()) / 10.0,
                  len(chef.missions_actives) / 10.0, manque_total / 10.0, n / 10.0,
                  chef.tick / 300.0,
                  min(cands[0][1].get("score", 0.0) / 200.0, 3.0) if cands else 0.0], np.float32)
    return X, G