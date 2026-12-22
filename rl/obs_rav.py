"""Observation d'un ravitailleur (version 2) : son état, et les choix qu'il peut faire.

Trois décisions apprises :
  1. `_etat_en_attente` (agents/ravitailleur.py) : « rien » / « servir » / « lac »
  2. `_prendre_prochain` : quel camion servir dans la file
  3. `_etat_remplissage` : « rester » au lac (continuer à remplir) / « partir » servir

Ce qui change par rapport à la version 1 (et qui limitait l'apprentissage) :
  - l'eau réelle de chaque camion est visible : le ravitailleur peut apprendre l'urgence
    (« ce camion est à sec ») au lieu de seulement « ce camion demande » ;
  - chaque option porte ses propres chiffres (gain attendu, eau restante après service,
    distance au camion, nombre de camions servis avec le réservoir actuel) : la politique
    peut comparer les options, pas seulement reconnaître l'état ;
  - le départ du lac devient une décision apprise. En version 1 c'était une règle fixe
    (quitter dès 50 d'eau), d'où un réservoir rempli à 10-25 % et des allers-retours.

Tout le reste du ravitailleur reste en règles : navigation, claims entre ravitailleurs (R2),
position d'attente sûre (R3/R7), position réactualisée (R4), transfert étalé (R6).
"""
import numpy as np

from agents import ravitailleur as _rav
from agents.navigation import cheb

VERSION = 2
N_GR = 12                     # contexte du ravitailleur
N_RP = 12                     # descripteur d'une option d'attente (3 one-hot + 9 valeurs)
N_RD = 10                     # descripteur d'une option de départ du lac (2 one-hot + 8)
N_RC = 7                      # descripteur d'un camion de la file
OPTIONS_ATTENTE = ("rien", "servir", "lac")
OPTIONS_LAC = ("rester", "partir")


def _actifs(rav):
    return [a for a in rav.camions_actifs.values()
            if rav.tick - a["tick"] <= 2 * _rav.DELAI_PEREMPTION_REQUETE]


def _cands(rav):
    """Camions de la file que personne d'autre ne sert."""
    return [e for e in rav.file_attente if not rav._claim_adverse(e["id"], e["pos"])]


def _meilleur(rav):
    """Camion le moins coûteux de la file, selon la règle (distance - attente)."""
    c = _cands(rav)
    if not c:
        return None
    pos = (rav.x, rav.y)
    return min(c, key=lambda e: cheb(pos, e["pos"])
               - _rav.POIDS_ATTENTE * (rav.tick - e["depuis"]))


def _besoin(e):
    return min(e.get("besoin", _rav.BESOIN_DEFAUT), _rav.TRANSFERT_MAX)


def _eau(e):
    return e.get("eau", _rav.BESOIN_DEFAUT)


def _n_sec(rav):
    """Camions connus dont le réservoir est vide : ils ne peuvent plus éteindre."""
    return sum(1 for a in _actifs(rav) if a.get("eau", _rav.BESOIN_DEFAUT) <= _rav.EAU_URGENCE)


def _besoin_file(rav):
    return min(sum(_besoin(e) for e in rav.file_attente), 400.0) / 400.0


def contexte(rav):
    T = float(rav.taille)
    m = _meilleur(rav)
    return np.array([
        rav.reservoir_eau / rav.capacite_max,
        min(len(rav.file_attente), 4) / 4.0,
        min(len(_actifs(rav)), 4) / 4.0,
        rav.x / T, rav.y / T,
        cheb((rav.x, rav.y), rav.position_lac) / T,
        min(rav.tick, 300) / 300.0,
        min(rav.eau_livree, 600.0) / 600.0,
        min(_n_sec(rav), 4) / 4.0,
        _besoin_file(rav),
        cheb((rav.x, rav.y), m["pos"]) / T if m is not None else 1.0,
        1.0 if rav._eau_adjacente() else 0.0,
    ], dtype=np.float32)


def desc_options(rav, opts):
    """Une ligne par option : one-hot de l'option + les chiffres de cette option."""
    T = float(rav.taille)
    m = _meilleur(rav)
    res = rav.reservoir_eau
    besoin = _besoin(m) if m is not None else 0.0
    gain = min(res, besoin)
    age = (min((rav.tick - m["depuis"]) / _rav.DELAI_PEREMPTION_REQUETE, 1.5)
           if m is not None else 0.0)
    d_cam = cheb((rav.x, rav.y), m["pos"]) / T if m is not None else 1.0
    d_lac = cheb((rav.x, rav.y), rav.position_lac) / T
    urgent = 1.0 if (m is not None and _eau(m) <= _rav.EAU_URGENCE) else 0.0
    servables = min(int(res // max(besoin, 1.0)), 3) / 3.0 if besoin > 0 else 0.0

    def ligne(o):
        oh = [1.0 if o == k else 0.0 for k in OPTIONS_ATTENTE]
        return oh + [res / rav.capacite_max,
                     gain / _rav.TRANSFERT_MAX,
                     (res - gain) / rav.capacite_max,
                     d_cam, d_lac, age, urgent, servables,
                     min(len(rav.file_attente), 4) / 4.0]

    return np.array([ligne(o) for o in opts], dtype=np.float32)


def desc_lac(rav, opts):
    """Une ligne par option de départ du lac : « rester » (remplir) ou « partir »."""
    T = float(rav.taille)
    m = _meilleur(rav)
    urgent = 1.0 if (m is not None and _eau(m) <= _rav.EAU_URGENCE) else 0.0
    return np.array([[
        1.0 if o == k else 0.0 for k in OPTIONS_LAC
    ] + [
        rav.reservoir_eau / rav.capacite_max,
        min(len(rav.file_attente), 4) / 4.0,
        _besoin_file(rav),
        urgent,
        cheb((rav.x, rav.y), rav.position_lac) / T,
        cheb((rav.x, rav.y), m["pos"]) / T if m is not None else 1.0,
        min(rav.tick, 300) / 300.0,
        min(rav.eau_livree, 600.0) / 600.0,
    ] for o in opts], dtype=np.float32)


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
            _besoin(e) / 100.0,
            min(_eau(e), 100.0) / 100.0,                    # urgence : eau restante
            1.0 if _eau(e) <= _rav.EAU_URGENCE else 0.0,
            cheb(e["pos"], rav.position_lac) / T,
            min(_dist_feu(rav, e["pos"]), 2 * T) / T,
        ])
    return np.array(rows, dtype=np.float32)