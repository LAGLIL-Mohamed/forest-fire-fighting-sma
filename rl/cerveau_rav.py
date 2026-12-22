"""Cerveau du ravitailleur : trois têtes, même attention que le camion.

  - `action` : quoi faire en attente (rien / servir / lac)
  - `camion` : quel camion de la file servir
  - `lac`    : combien remplir avant de quitter le lac (rester / partir)

La tête `lac` est nouvelle : un ancien modèle (action + camion seulement) reste lisible
avec `strict=False`, mais `PolitiqueRavRL.charger` refuse de jouer sans elle.
"""
import torch.nn as nn

from rl.cerveau import Tete
from rl.obs_rav import N_GR, N_RC, N_RD, N_RP


class CerveauRav(nn.Module):
    def __init__(self):
        super().__init__()
        self.action = Tete(N_RP, N_GR)
        self.camion = Tete(N_RC, N_GR)
        self.lac = Tete(N_RD, N_GR)