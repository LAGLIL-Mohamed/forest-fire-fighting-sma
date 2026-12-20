"""Prédicteur de feu de l'Évaluateur : petit CNN entièrement convolutif.

Entrée (B, N_CANAUX, T, T) -> logits (B, T, T) : probabilité qu'une case brûle dans l'horizon.
Dilatations 1, 2, 4, 8, 1 : champ réceptif ~35 cases (> carte de 30) : chaque case voit toute la carte.
"""
import os

import numpy as np
import torch
import torch.nn as nn

from rl.obs_evaluateur import N_CANAUX


class _Bloc(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=d, dilation=d)
        self.b = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return x + self.b(torch.relu(self.a(x)))


class PredicteurFeu(nn.Module):
    def __init__(self, largeur=32):
        super().__init__()
        self.largeur = largeur
        self.entree = nn.Conv2d(N_CANAUX, largeur, 3, padding=1)
        self.blocs = nn.Sequential(*[_Bloc(largeur, d) for d in (1, 2, 4, 8, 1)])
        self.sortie = nn.Conv2d(largeur, 1, 1)
        nn.init.constant_(self.sortie.bias, -4.0)      # départ proche de la fréquence moyenne (~2 %)

    def forward(self, x):
        h = torch.relu(self.entree(x))
        return self.sortie(self.blocs(h)).squeeze(1)

    @torch.no_grad()
    def caracteristiques(self, x):
        """x (B, N_CANAUX, T, T) -> (cartes de caractéristiques (B, largeur, T, T), logits (B, T, T))."""
        self.eval()
        F = self.blocs(torch.relu(self.entree(x)))
        return F, self.sortie(F).squeeze(1)

    @torch.no_grad()
    def predire(self, X, lot=256):
        """X numpy (N, N_CANAUX, T, T) -> probabilités numpy (N, T, T)."""
        self.eval()
        sorties = []
        for i in range(0, len(X), lot):
            x = torch.from_numpy(np.asarray(X[i:i + lot], dtype=np.float32))
            sorties.append(torch.sigmoid(self(x)).numpy())
        if not sorties:
            return np.zeros((0,) + tuple(X.shape[2:]), np.float32)
        return np.concatenate(sorties)

    def sauver(self, chemin):
        os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
        torch.save({"largeur": self.largeur, "etat": self.state_dict()}, chemin)

    @staticmethod
    def charger(chemin):
        d = torch.load(chemin, map_location="cpu")
        m = PredicteurFeu(d["largeur"])
        m.load_state_dict(d["etat"])
        m.eval()
        return m


def charger_donnees(chemins):
    """Concatène un ou plusieurs fichiers .npz produits par rl.donnees_evaluateur."""
    parts = [np.load(c) for c in chemins]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("X", "Y", "M", "seed", "tick")}