"""Observation d'un ravitailleur : son état, et les options d'action quand il attend.

Deux décisions apprises :
  1. `_etat_en_attente` (agents/ravitailleur.py) : « rien » / « servir » / « lac »
  2. `_prendre_prochain` : quel camion servir dans la file (au lieu de la règle
     distance - 0.2 x attente)

Tout le reste du ravitailleur reste en règles : navigation, claims entre ravitailleurs (R2),
position d'attente sûre (R3/R7), position réactualisée (R4), transfert étalé (R6).
"""
import numpy as np

from agents import ravitailleur as _rav
from agents.navigation import cheb

N_GR = 8                      # contexte du ravitailleur
N_RP = 9                      # descripteur d'une option (3 one-hot + 6 valeurs)
N_RC = 5                      # descripteur d'un camion de la file
OPTIONS_ATTENTE = ("rien", "servir", "lac")


def _actifs(rav):
    return [a for a in rav.camions_actifs.values()
            if rav.tick - a["tick"] <= 2 * _rav.DELAI_PEREMPTION_REQUETE]


def _meilleur(rav):
    """Camion le moins coûteux de la file, selon la règle (distance - attente)."""
    pos = (rav.x, rav.y)
    cands = [e for e in rav.file_attente if not rav._claim_adverse(e["id"], e["pos"])]
    if not cands:
        return None
    return min(cands, key=lambda e: cheb(pos, e["pos"])
               - _rav.POIDS_ATTENTE * (rav.tick - e["depuis"]))


def contexte(rav):
    T = float(rav.taille)
    return np.array([
        rav.reservoir_eau / rav.capacite_max,
        min(len(rav.file_attente), 4) / 4.0,
        min(len(_actifs(rav)), 4) / 4.0,
        rav.x / T, rav.y / T,
        cheb((rav.x, rav.y), rav.position_lac) / T,
        min(rav.tick, 300) / 300.0,
        min(rav.eau_livree, 300.0) / 300.0,
    ], dtype=np.float32)


def desc_options(rav, opts):
    """Une ligne par option : one-hot de l'option + état commun chiffré."""
    T = float(rav.taille)
    m = _meilleur(rav)
    dist = cheb((rav.x, rav.y), m["pos"]) / T if m is not None else 1.0
    age = (min((rav.tick - m["depuis"]) / _rav.DELAI_PEREMPTION_REQUETE, 1.5)
           if m is not None else 0.0)

    def ligne(o):
        oh = [1.0 if o == k else 0.0 for k in OPTIONS_ATTENTE]
        return oh + [rav.reservoir_eau / rav.capacite_max,
                     min(len(rav.file_attente), 4) / 4.0,
                     cheb((rav.x, rav.y), rav.position_lac) / T,
                     dist, age,
                     1.0 if _actifs(rav) else 0.0]

    return np.array([ligne(o) for o in opts], dtype=np.float32)


def _dist_feu(rav, pos):
    """Distance au feu connu le plus proche (ou au lac s'il n'y en a aucun)."""
    feux = rav.memoire.feux
    if not feux:
        return cheb(pos, rav.position_lac)
    return min(cheb(pos, f) for f in feux)


def desc_camions(rav, idx):
    """Une ligne par camion candidat de `rav.file_attente` (indices `idx`)."""
    T = float(rav.taille)
    rows = []
    for k in idx:
        e = rav.file_attente[k]
        rows.append([
            cheb((rav.x, rav.y), e["pos"]) / T,
            min(rav.tick - e["depuis"], 12) / _rav.DELAI_PEREMPTION_REQUETE,
            min(e.get("besoin", _rav.BESOIN_DEFAUT), 100.0) / 100.0,
            cheb(e["pos"], rav.position_lac) / T,
            min(_dist_feu(rav, e["pos"]), 2 * T) / T,
        ])
    return np.array(rows, dtype=np.float32)
