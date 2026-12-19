"""Cerveau du camion : deux têtes (cible, eau) qui réutilisent la tête à attention du drone."""
import torch.nn as nn

from rl.cerveau import Tete
from rl.obs_camion import N_GC, N_CC, N_EAU


class CerveauCamion(nn.Module):
    def __init__(self):
        super().__init__()
        self.cible = Tete(N_CC, N_GC)     # quelle case du foyer attaquer
        self.eau = Tete(N_EAU, N_GC)      # continuer / recharger base / lac / ravitailleur

    def tete(self, kind):
        return self.cible if kind == "cible" else self.eau
