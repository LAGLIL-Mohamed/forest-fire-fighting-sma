"""Cerveau du ravitailleur : deux têtes (quel moment / quel camion), même attention que le camion.

  - `action` : quoi faire en attente (rien / servir / lac)
  - `camion` : quel camion de la file servir
"""
import torch.nn as nn

from rl.cerveau import Tete
from rl.obs_rav import N_GR, N_RC, N_RP


class CerveauRav(nn.Module):
    def __init__(self):
        super().__init__()
        self.action = Tete(N_RP, N_GR)
        self.camion = Tete(N_RC, N_GR)
