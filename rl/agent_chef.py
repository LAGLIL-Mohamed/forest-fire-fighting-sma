"""Politique du Chef, branchée sur agents/chef_unite.py. Deux décisions :
  - choisir(...)      : quelles offres accepter pour un foyer
  - decider_cfp(...)  : pour chaque foyer candidat, lancer l'appel d'offres ou non, et combien de camions
Chaque décision n'est apprise que si sa tête est présente dans le fichier chargé (sinon : règles).

Modes : "regles" (copie les règles + enregistre, pour l'imitation),
        "appris" (production), "echantillon" (PPO : tirages au hasard, log-proba enregistrée).
"""
import os

import numpy as np
import torch
from torch.distributions import Bernoulli, Categorical

import config as C
from rl.cerveau_chef import CerveauChef
from rl.obs_chef import desc_offres, contexte_chef, desc_cfp


class PolitiqueChef:
    def __init__(self, cerveau=None, mode="appris", trace=False, offres_actif=True, cfp_actif=True):
        self.cerveau = cerveau or CerveauChef()
        self.mode = mode
        self.trace = [] if trace else None
        self.temp = 1.0
        self.offres_actif = offres_actif
        self.cfp_actif = cfp_actif
        self.ech_offres = False        # mode "echantillon" : tirer aussi les offres (sinon : meilleur choix)

    # ------------------------------------------------------------ acceptation des offres
    def choisir(self, chef, fid, m, valides):
        """Retourne la liste des agents gagnants (n = m["n"] < len(valides))."""
        n = m["n"]
        regles = [o["agent"] for o in valides[:n]]
        if self.mode != "regles" and not self.offres_actif:
            return regles
        X = desc_offres(chef, fid, valides)
        G = contexte_chef(chef, fid, valides)
        if self.mode == "regles":
            if self.trace is not None:
                self.trace.append({"kind": "offre", "X": X, "G": G, "n": n, "t": chef.tick})
            return regles
        K = len(X)
        tirage = self.mode == "echantillon" and self.ech_offres
        with torch.no_grad():
            lg = self.cerveau.offres(torch.from_numpy(X)[None], torch.from_numpy(G)[None],
                                     torch.ones(1, K, dtype=torch.bool))[0]
            if not tirage:
                ordre, lp = lg.argsort(descending=True)[:n].tolist(), 0.0
            else:
                rest = torch.ones(K, dtype=torch.bool)
                ordre, lp = [], 0.0
                for _ in range(min(n, K)):
                    d = Categorical(logits=(lg / self.temp).masked_fill(~rest, -1e9))
                    a = int(d.sample())
                    lp += float(d.log_prob(torch.tensor(a)))
                    ordre.append(a)
                    rest[a] = False
        if self.trace is not None:
            self.trace.append({"kind": "offre", "X": X, "G": G, "n": n, "a": ordre, "lp": lp,
                               "t": chef.tick})
        return [valides[i]["agent"] for i in ordre]

    # ------------------------------------------------------------ appel d'offres
    def cfp_pret(self):
        return self.mode == "regles" or self.cfp_actif

    @staticmethod
    def _regles_cfp(chef, cands):
        P = C.CHEF
        out = {}
        for fid, info in cands:
            seuil = P["SCORE_MIN_ALERTE"].get(info["type"], P["SCORE_MIN_DEFAUT"])
            manque = info["besoin"] - len(chef.agents_assignes.get(fid, ()))
            out[fid] = manque if (info["score"] >= seuil and manque > 0) else 0
        return out

    def decider_cfp(self, chef, cands):
        """cands : [(fid, info)] triés par score. Retourne {fid: nombre de camions demandés (0 = pas d'appel)}."""
        if not cands:
            return {}
        X, G = desc_cfp(chef, cands)
        cands = cands[:len(X)]
        K = len(X)
        regles = self._regles_cfp(chef, cands)
        if self.mode == "regles":
            if self.trace is not None:
                self.trace.append({
                    "kind": "cfp", "X": X, "G": G, "t": chef.tick,
                    "launch": np.array([regles[f] > 0 for f, _ in cands], np.float32),
                    "n": np.array([max(1, min(4, regles[f])) for f, _ in cands], np.int64)})
            return regles
        with torch.no_grad():
            o = self.cerveau.cfp(torch.from_numpy(X)[None], torch.from_numpy(G)[None],
                                 torch.ones(1, K, dtype=torch.bool))[0]
            if self.mode == "appris":
                lancer = (torch.sigmoid(o[:, 0]) > 0.5).float()
                nb = o[:, 1:5].argmax(1)
                lp = 0.0
            else:
                dl = Bernoulli(logits=o[:, 0] / self.temp)
                dn = Categorical(logits=o[:, 1:5] / self.temp)
                lancer, nb = dl.sample(), dn.sample()
                lp = float((dl.log_prob(lancer) + lancer * dn.log_prob(nb)).sum())
        if self.trace is not None:
            self.trace.append({"kind": "cfp", "X": X, "G": G, "t": chef.tick,
                               "a_lancer": lancer.numpy().copy(), "a_n": nb.numpy().copy(), "lp": lp})
        return {f: (int(nb[i]) + 1 if lancer[i] > 0.5 else 0) for i, (f, _) in enumerate(cands)}

    # ------------------------------------------------------------
    def sauver(self, chemin):
        os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
        sd = {k: v for k, v in self.cerveau.state_dict().items()
              if (k.startswith("offres.") and self.offres_actif)
              or (k.startswith("cfp.") and self.cfp_actif)}
        torch.save(sd, chemin)

    @staticmethod
    def charger(chemin, mode="appris"):
        sd = torch.load(chemin, map_location="cpu")
        c = CerveauChef()
        c.load_state_dict(sd, strict=False)
        return PolitiqueChef(c, mode=mode,
                             offres_actif=any(k.startswith("offres.") for k in sd),
                             cfp_actif=any(k.startswith("cfp.") for k in sd))