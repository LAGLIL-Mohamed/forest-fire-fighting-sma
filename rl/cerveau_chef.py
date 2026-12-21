"""Cerveau du Chef : deux têtes à attention.
  offres : note chaque offre reçue (quelle offre accepter)           -> réutilise la tête du drone
  cfp    : pour chaque foyer candidat, sortie 0 = lancer l'appel (logit), sorties 1-4 = nombre de camions
"""
import torch
import torch.nn as nn

from rl.cerveau import Tete, D
from rl.obs_chef import N_OF, N_GF, N_DF, N_GG


class TeteCfp(nn.Module):
    def __init__(self, n_desc=N_DF, n_ctx=N_GG):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_desc + n_ctx, D), nn.ReLU(), nn.Linear(D, D))
        self.att = nn.MultiheadAttention(D, 4, batch_first=True)
        self.norm = nn.LayerNorm(D)
        self.sortie = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 5))

    def forward(self, X, G, masque):
        """X (B,K,n) | G (B,n_ctx) | masque (B,K) -> (B,K,5)"""
        h = self.enc(torch.cat([X, G[:, None, :].expand(-1, X.shape[1], -1)], dim=-1))
        a, _ = self.att(h, h, h, key_padding_mask=~masque, need_weights=False)
        return self.sortie(self.norm(h + a))


class CerveauChef(nn.Module):
    def __init__(self):
        super().__init__()
        self.offres = Tete(N_OF, N_GF)
        self.cfp = TeteCfp()