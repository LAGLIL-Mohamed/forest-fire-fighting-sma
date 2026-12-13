"""Paramètres réglables de l'équipe : camions, ravitailleurs, Chef, Évaluateur.
Ils sont écrits dans les modules / dictionnaires de config avant chaque partie,
donc aucune modification des agents n'est nécessaire."""
import numpy as np

import config as C
import agents.camion as _cam
import agents.ravitailleur as _rav

# (cible, nom, minimum, maximum)
CANDIDATS = [
    ("camion", "SEUIL_EAU_ANTICIPE",    10, 80),
    ("camion", "SEUIL_EAU_REPLI",       20, 90),
    ("camion", "SEUIL_REPRISE_MISSION", 30, 100),
    ("camion", "SEUIL_EAU_PROPOSITION",  5, 50),
    ("camion", "TEMPS_DIRECT_MAX",       2, 30),
    ("camion", "RAYON_ENCHAINE",         4, 20),
    ("camion", "POIDS_EAU_OFFRE",        0, 2),
    ("rav",    "NIVEAU_ANTICIPATION",   10, 70),
    ("chef",   "PERIODE_RELANCE",        2, 15),
    ("eval",   "POIDS_MENACE",           0, 100),
    ("eval",   "POIDS_CROISSANCE",       0, 60),
    ("eval",   "POIDS_TAILLE",           0, 3),
    ("eval",   "HORIZON_EXTINCTION",     5, 40),
    ("eval",   "MAX_CAMIONS_FOYER",      1, 6),
]


def _table(cible):
    return {"chef": C.CHEF, "eval": C.EVAL}.get(cible)


def _module(cible):
    return {"camion": _cam, "rav": _rav}.get(cible)


def _existe(cible, nom):
    t = _table(cible)
    return (nom in t) if t is not None else hasattr(_module(cible), nom)


def _lire(cible, nom):
    t = _table(cible)
    return t[nom] if t is not None else getattr(_module(cible), nom)


def _ecrire(cible, nom, v):
    t = _table(cible)
    if t is not None:
        t[nom] = v
    else:
        setattr(_module(cible), nom, v)


# Paramètres présents dans TON code ; valeurs lues à l'import = règles d'origine
PARAMS  = [p for p in CANDIDATS if _existe(p[0], p[1])]
NOMS    = [f"{c}.{n}" for c, n, _, _ in PARAMS]
BAS     = np.array([p[2] for p in PARAMS], dtype=float)
HAUT    = np.array([p[3] for p in PARAMS], dtype=float)
DEFAUT  = np.array([float(_lire(c, n)) for c, n, _, _ in PARAMS])
ENTIER  = [isinstance(_lire(c, n), int) for c, n, _, _ in PARAMS]
ECHELLE = (HAUT - BAS) / 4.0          # 1 unité de z = un quart de la plage


class ParamsEquipe:
    def __init__(self, valeurs=None):
        v = DEFAUT if valeurs is None else valeurs
        self.v = np.clip(np.array(v, dtype=float), BAS, HAUT)

    def appliquer(self):
        for (c, n, _, _), x, ent in zip(PARAMS, self.v, ENTIER):
            _ecrire(c, n, int(round(x)) if ent else float(x))

    def sauver(self, chemin):
        import os
        os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
        np.savez(chemin, noms=np.array(NOMS), v=self.v)

    @staticmethod
    def charger(chemin):
        d = np.load(chemin)
        vals = dict(zip([str(n) for n in d["noms"]], d["v"]))
        return ParamsEquipe([vals.get(n, DEFAUT[i]) for i, n in enumerate(NOMS)])

    def __repr__(self):
        return ", ".join(f"{n}={x:.2f}" for n, x in zip(NOMS, self.v))


class EspaceEquipe:
    """Vecteur d'optimisation z (départ = 0) <-> paramètres d'équipe."""

    def __init__(self, depart=None):
        self.ref = ParamsEquipe.charger(depart) if depart else ParamsEquipe()
        self.dim = len(PARAMS)

    def vers_params(self, z):
        return ParamsEquipe(self.ref.v + ECHELLE * np.asarray(z, dtype=float))