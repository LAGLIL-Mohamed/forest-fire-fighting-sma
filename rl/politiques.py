"""Politique apprise du drone.

score(cible)    = w_cible . features + residuel_MLP(features)
score(waypoint) = w_explo . features
Point de départ = comportement actuel à l'identique (poids à la main, résiduel nul).
"""
import os
import numpy as np

from agents.drone import W_CIBLE_DEFAUT, W_EXPLO_DEFAUT

N_CIBLE = len(W_CIBLE_DEFAUT)      # 11
N_EXPLO = len(W_EXPLO_DEFAUT)      # 5
H = 8                              # neurones cachés
ECH_SORTIE = 20.0                  # unité de score du résiduel

NOMS_CIBLE = ["age", "distance", "repulsion", "recente", "risque", "bord",
              "sous_vent", "prediction", "orphelin", "batterie", "intensite"]
NOMS_EXPLO = ["age_zone", "distance", "repulsion", "risque", "quadrant"]

# Signes imposés pour garder le sens des critères (0 = libre)
SIGNE_CIBLE = np.array([+1, -1, -1, -1, +1, +1, +1, +1, +1, 0, 0])
SIGNE_EXPLO = np.array([+1, -1, -1, +1, -1])

# Amplitude typique de chaque paramètre (1 unité de z = cette valeur)
ECH_W_CIBLE = np.array([1.0, 1.0, 15.0, 50.0, 30.0, 8.0, 15.0, 10.0, 40.0, 10.0, 10.0])
ECH_W_EXPLO = np.array([1.0, 1.5, 40.0, 60.0, 0.5])
ECH_MLP = 0.5


def _contraindre(w, signe):
    w = np.array(w, dtype=float)
    w[signe > 0] = np.maximum(w[signe > 0], 0.0)
    w[signe < 0] = np.minimum(w[signe < 0], 0.0)
    return w


class PolitiqueDrone:
    def __init__(self, w_cible=None, w_explo=None, W1=None, b1=None, W2=None, b2=None):
        self.w_cible = np.array(W_CIBLE_DEFAUT if w_cible is None else w_cible, dtype=float)
        self.w_explo = np.array(W_EXPLO_DEFAUT if w_explo is None else w_explo, dtype=float)
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2

    @property
    def a_mlp(self):
        return self.W2 is not None

    @staticmethod
    def defaut():
        return PolitiqueDrone()

    def residuel(self, Fn):
        h = np.tanh(Fn @ self.W1.T + self.b1)
        return ECH_SORTIE * (h @ self.W2 + self.b2)

    def appliquer(self, drone):
        drone.w_cible = self.w_cible
        drone.w_explo = self.w_explo
        drone.residuel = self.residuel if self.a_mlp else None

    def sauver(self, chemin):
        os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
        data = dict(w_cible=self.w_cible, w_explo=self.w_explo)
        if self.a_mlp:
            data.update(W1=self.W1, b1=self.b1, W2=self.W2, b2=np.array(self.b2))
        np.savez(chemin, **data)

    @staticmethod
    def charger(chemin):
        d = np.load(chemin)
        mlp = "W1" in d.files
        return PolitiqueDrone(d["w_cible"], d["w_explo"],
                              d["W1"] if mlp else None, d["b1"] if mlp else None,
                              d["W2"] if mlp else None, float(d["b2"]) if mlp else None)


class Espace:
    """Vecteur d'optimisation z (départ = 0) <-> politique. theta = référence + échelle * z."""

    def __init__(self, mlp=False, explo=True, depart=None):
        self.mlp, self.explo = mlp, explo
        self.ref = PolitiqueDrone.charger(depart) if depart else PolitiqueDrone.defaut()
        if self.ref.a_mlp:
            self.mlp_ref = (self.ref.W1, self.ref.b1, self.ref.W2, float(self.ref.b2))
        elif mlp:
            rng = np.random.default_rng(0)       # même initialisation dans tous les processus
            self.mlp_ref = (rng.normal(0.0, 0.3, (H, N_CIBLE)), np.zeros(H),
                            np.zeros(H), 0.0)
        else:
            self.mlp_ref = None
        self.dim = (N_CIBLE + (N_EXPLO if explo else 0)
                    + (H * N_CIBLE + H + H + 1 if mlp else 0))

    def vers_politique(self, z):
        z = np.asarray(z, dtype=float)
        i = 0
        wc = _contraindre(self.ref.w_cible + ECH_W_CIBLE * z[i:i + N_CIBLE], SIGNE_CIBLE)
        i += N_CIBLE
        if self.explo:
            we = _contraindre(self.ref.w_explo + ECH_W_EXPLO * z[i:i + N_EXPLO], SIGNE_EXPLO)
            i += N_EXPLO
        else:
            we = self.ref.w_explo
        W1 = b1 = W2 = b2 = None
        if self.mlp:
            r = self.mlp_ref
            W1 = r[0] + ECH_MLP * z[i:i + H * N_CIBLE].reshape(H, N_CIBLE); i += H * N_CIBLE
            b1 = r[1] + ECH_MLP * z[i:i + H]; i += H
            W2 = r[2] + ECH_MLP * z[i:i + H]; i += H
            b2 = float(r[3] + ECH_MLP * z[i])
        elif self.mlp_ref is not None:
            W1, b1, W2, b2 = self.mlp_ref
        return PolitiqueDrone(wc, we, W1, b1, W2, b2)