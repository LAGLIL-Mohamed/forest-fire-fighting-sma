"""Politique RL du drone, branchée sur agents/drone.py (voir _choisir_cible / _choisir_waypoint).

Modes :
  "regles"      : le drone agit comme les règles d'origine, on enregistre (observation, choix)
                  -> données pour l'imitation
  "argmax"      : le cerveau choisit le meilleur candidat (évaluation / production)
  "echantillon" : le cerveau tire au hasard selon ses probabilités (entraînement PPO)
"""
import os

import numpy as np
import torch
from torch.distributions import Categorical

from rl.cerveau import Cerveau
from rl.obs import desc_cibles, desc_explo, contexte, K_MAX


class PolitiqueDroneRL:
    def __init__(self, cerveau=None, mode="argmax", trace=False):
        self.cerveau = cerveau or Cerveau()
        self.mode = mode
        self.trace = [] if trace else None
        self.t = 0                      # tick courant (renseigné par la boucle de partie)

    @property
    def copie_regles(self):
        return self.mode == "regles"

    def appliquer(self, drone):
        drone.agent_rl = self

    # ------------------------------------------------------------------
    def choisir_cible(self, d, cands, i_regles):
        return self._decider("cible", d, desc_cibles(d, cands), i_regles)

    def choisir_explo(self, d, cands, i_regles):
        return self._decider("explo", d, desc_explo(d, cands), i_regles)

    def _decider(self, kind, d, X, i_regles):
        G = contexte(d)
        K = len(X)
        if K > K_MAX:                                   # on garde les K_MAX plus prometteurs
            sel = np.argsort(-(X[:, 3] - X[:, 2]))[:K_MAX]     # âge - distance
            if i_regles is not None and i_regles not in sel:
                sel[-1] = i_regles
        else:
            sel = np.arange(K)
        Xs = X[sel]
        lp = 0.0
        if self.mode == "regles":
            a = int(np.where(sel == i_regles)[0][0])
        else:
            with torch.no_grad():
                logits = self.cerveau.tete(kind)(
                    torch.from_numpy(Xs)[None], torch.from_numpy(G)[None],
                    torch.ones(1, len(sel), dtype=torch.bool))[0]
                if self.mode == "echantillon":
                    dist = Categorical(logits=logits)
                    a = int(dist.sample())
                    lp = float(dist.log_prob(torch.tensor(a)))
                else:
                    a = int(logits.argmax())
        if self.trace is not None:
            self.trace.append({"kind": kind, "X": Xs, "G": G, "a": a, "lp": lp,
                               "t": self.t, "drone": d.id})
        return int(sel[a])

    # ------------------------------------------------------------------
    def sauver(self, chemin):
        os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
        torch.save(self.cerveau.state_dict(), chemin)

    @staticmethod
    def charger(chemin, mode="argmax"):
        c = Cerveau()
        c.load_state_dict(torch.load(chemin, map_location="cpu"))
        return PolitiqueDroneRL(c, mode=mode)
