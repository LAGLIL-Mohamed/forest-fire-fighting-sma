"""Cerveau du drone : un réseau, deux têtes (couverture, exploration).

Chaque candidat est encodé avec le contexte du drone, puis une attention lui permet de
se comparer aux autres candidats (ce qui est déjà pris, ce qui est redondant), avant
de recevoir un score. Les têtes sont indépendantes de K (nombre de candidats variable).
"""
import torch
import torch.nn as nn

from rl.obs import N_G, N_C, N_E

D = 64


class Tete(nn.Module):
    def __init__(self, n_desc, n_ctx=N_G):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_desc + n_ctx, D), nn.ReLU(), nn.Linear(D, D))
        self.att = nn.MultiheadAttention(D, 4, batch_first=True)
        self.norm = nn.LayerNorm(D)
        self.sortie = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 1))

    def forward(self, X, G, masque):
        """X (B,K,n) | G (B,N_G) | masque (B,K) True = candidat valide -> logits (B,K)"""
        h = self.enc(torch.cat([X, G[:, None, :].expand(-1, X.shape[1], -1)], dim=-1))
        a, _ = self.att(h, h, h, key_padding_mask=~masque, need_weights=False)
        h = self.norm(h + a)
        return self.sortie(h).squeeze(-1).masked_fill(~masque, -1e9)


class Cerveau(nn.Module):
    def __init__(self):
        super().__init__()
        self.cible = Tete(N_C)        # phase couverture du feu
        self.explo = Tete(N_E)        # phase exploration

    def tete(self, kind):
        return self.cible if kind == "cible" else self.explo