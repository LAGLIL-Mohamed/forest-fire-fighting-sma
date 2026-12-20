"""Têtes de décision de l'Évaluateur : à partir du descripteur d'un foyer, sorties
   0 : log(1 + score de priorité)     1-4 : besoin en camions (1..4)
   5 : alerte maison (logit)          6 : risque pour les maisons (logit)
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Categorical, Normal


class TetesFoyer(nn.Module):
    def __init__(self, d_in, h=64):
        super().__init__()
        self.d_in = d_in
        self.h = h
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, 7))
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sigma", torch.ones(d_in))

    def forward(self, x):
        return self.net((x - self.mu) / self.sigma)

    @torch.no_grad()
    def decider(self, D):
        """D numpy (n, d_in) -> score, besoin (1..4), alerte (proba), risque (proba)."""
        self.eval()
        o = self(torch.from_numpy(np.asarray(D, np.float32)))
        score = torch.expm1(o[:, 0].clamp(0.0, 7.0)).numpy()
        besoin = (o[:, 1:5].argmax(1) + 1).numpy()
        return score, besoin, torch.sigmoid(o[:, 5]).numpy(), torch.sigmoid(o[:, 6]).numpy()


def lois(o, temp, sigma_score):
    """Politique stochastique (PPO) : besoin (catégorielle), alerte (Bernoulli), log-score (gaussienne)."""
    return (Categorical(logits=o[:, 1:5] / temp), Bernoulli(logits=o[:, 5] / temp),
            Normal(o[:, 0], sigma_score))


def log_prob(o, b, a, sl, temp, sigma_score):
    db, da, ds = lois(o, temp, sigma_score)
    return db.log_prob(b) + da.log_prob(a) + ds.log_prob(sl)