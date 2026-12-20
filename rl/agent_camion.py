"""Politique RL du camion, branchée sur agents/camion.py
(_choisir_cible_foyer et _decider_eau).

Modes : "regles" (copie les règles + enregistre les décisions, pour l'imitation),
        "argmax" (production), "echantillon" (entraînement PPO).
"""
import os

import numpy as np
import torch
from torch.distributions import Categorical

from rl.cerveau_camion import CerveauCamion
from rl.obs_camion import desc_cibles, desc_eau, contexte
from rl.obs import K_MAX


class PolitiqueCamionRL:
    def __init__(self, cerveau=None, mode="argmax", trace=False):
        self.cerveau = cerveau or CerveauCamion()
        self.mode = mode
        self.trace = [] if trace else None
        self.t = 0
        self.temp = 1.0                 # température d'échantillonnage (exploration PPO)

    @property
    def copie_regles(self):
        return self.mode in ("regles", "dagger")

    def appliquer(self, camion):
        camion.agent_rl = self

    def choisir_cible(self, cam, cands, i_regles):
        return self._decider("cible", cam, desc_cibles(cam, cands), i_regles)

    def choisir_eau(self, cam, opts, i_regles):
        return self._decider("eau", cam, desc_eau(cam, opts), i_regles)

    def _decider(self, kind, cam, X, i_regles):
        G = contexte(cam)
        sel = np.arange(min(len(X), K_MAX))      # les candidats arrivent déjà triés par les règles
        Xs = X[sel]
        lp = 0.0
        if self.mode == "regles":
            a = int(i_regles)
        else:
            with torch.no_grad():
                logits = self.cerveau.tete(kind)(
                    torch.from_numpy(Xs)[None], torch.from_numpy(G)[None],
                    torch.ones(1, len(sel), dtype=torch.bool))[0]
                if self.mode == "echantillon":
                    dist = Categorical(logits=logits / self.temp)
                    a = int(dist.sample())
                    lp = float(dist.log_prob(torch.tensor(a)))
                else:
                    a = int(logits.argmax())
        if self.trace is not None:
            self.trace.append({"kind": kind, "X": Xs, "G": G, "a": a, "lp": lp,
                               "t": self.t, "agent": cam.id,
                               "label": int(i_regles) if self.copie_regles else a})
        return int(sel[a])

    def sauver(self, chemin):
        os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
        torch.save(self.cerveau.state_dict(), chemin)

    @staticmethod
    def charger(chemin, mode="argmax"):
        c = CerveauCamion()
        c.load_state_dict(torch.load(chemin, map_location="cpu"))
        return PolitiqueCamionRL(c, mode=mode)