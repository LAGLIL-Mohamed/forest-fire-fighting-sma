"""Politique RL du ravitailleur, branchée sur agents/ravitailleur.py.

Deux décisions apprises :
  - `choisir`        : quoi faire en attente (rien / servir / lac) — `_etat_en_attente`
  - `choisir_camion` : quel camion de la file servir — `_prendre_prochain`

Modes : "regles" (copie la règle + enregistre les décisions, pour l'imitation),
        "argmax" (production), "echantillon" (entraînement PPO).
"""
import os

import numpy as np
import torch
from torch.distributions import Categorical

from rl.cerveau_rav import CerveauRav
from rl.obs import K_MAX
from rl.obs_rav import contexte, desc_camions, desc_options


class PolitiqueRavRL:
    def __init__(self, cerveau=None, mode="argmax", trace=False):
        self.cerveau = cerveau or CerveauRav()
        self.mode = mode
        self.trace = [] if trace else None
        self.temp = 1.0                 # température d'échantillonnage (exploration PPO)

    @property
    def copie_regles(self):
        return self.mode == "regles"

    def appliquer(self, rav):
        rav.agent_rl = self

    def _choisir_tete(self, tete, X, G, i_regles, kind, rav):
        """Renvoie l'indice local choisi dans X (0..K_MAX-1) et enregistre la décision."""
        sel = np.arange(min(len(X), K_MAX))
        Xs = X[sel]
        lp = 0.0
        if self.mode == "regles":
            a = int(i_regles)
        else:
            with torch.no_grad():
                logits = tete(torch.from_numpy(Xs)[None], torch.from_numpy(G)[None],
                              torch.ones(1, len(sel), dtype=torch.bool))[0]
                if self.mode == "echantillon":
                    dist = Categorical(logits=logits / self.temp)
                    a = int(dist.sample())
                    lp = float(dist.log_prob(torch.tensor(a)))
                else:
                    a = int(logits.argmax())
        if self.trace is not None:
            self.trace.append({"X": Xs, "G": G, "a": a, "lp": lp, "t": rav.tick,
                               "agent": rav.id, "kind": kind,
                               "label": int(i_regles) if self.copie_regles else a})
        return int(sel[a])

    def choisir(self, rav, opts, i_regles):
        """Quoi faire en attente. Renvoie l'indice de l'option choisie dans `opts`."""
        return self._choisir_tete(self.cerveau.action, desc_options(rav, opts),
                                  contexte(rav), i_regles, "attente", rav)

    def choisir_camion(self, rav, cands, i_regles):
        """Quel camion servir. `cands` = indices dans `rav.file_attente`."""
        return self._choisir_tete(self.cerveau.camion, desc_camions(rav, cands),
                                  contexte(rav), i_regles, "camion", rav)

    def sauver(self, chemin):
        os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
        torch.save(self.cerveau.state_dict(), chemin)

    @staticmethod
    def charger(chemin, mode="argmax"):
        c = CerveauRav()
        c.load_state_dict(torch.load(chemin, map_location="cpu"), strict=False)
        return PolitiqueRavRL(c, mode=mode)
