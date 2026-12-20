"""Cerveau de l'Évaluateur, branché dans agents/evaluateur.py.

 - un prédicteur de feu (CNN) lit la carte connue et en extrait des caractéristiques ;
 - des têtes apprises décident, pour chaque foyer : score de priorité, besoin en camions,
   risque pour les maisons, alerte.
Le regroupement des cases en foyers reste une perception fixe.

Modes : "regles" (l'Évaluateur garde ses règles ; on enregistre descripteur + décision des règles,
        pour l'imitation), "appris" (production : le modèle décide),
        "echantillon" (PPO : le modèle décide en tirant au hasard, et on enregistre ses tirages).
"""
import os

import numpy as np
import torch

import config as C
from rl.obs_evaluateur import observation
from rl.obs_foyer import descripteurs, dim
from rl.cerveau_evaluateur import PredicteurFeu
from rl.cerveau_foyers import TetesFoyer, lois


class PolitiqueEvaluateur:
    def __init__(self, predicteur, tetes=None, mode="appris", trace=False):
        self.predicteur = predicteur.eval()
        self.tetes = tetes.eval() if tetes is not None else None
        self.mode = mode
        self.trace = [] if trace else None
        self.F = None
        self.proba = None
        self.temp = 2.0                 # température d'exploration (mode "echantillon")
        self.sigma_score = 0.25         # bruit sur le log-score (mode "echantillon")

    def reinit(self):
        self.F = None
        self.proba = None

    def pret(self):
        return self.F is not None

    @torch.no_grad()
    def preparer(self, ev):
        """Une fois tous les PERIODE_ENVOI ticks, après mise à jour de l'historique."""
        if not ev.zones_prioritaires:
            self.reinit()
            return
        x = torch.from_numpy(observation(ev)[None])
        F, logits = self.predicteur.caracteristiques(x)
        self.F = F[0].numpy()
        self.proba = torch.sigmoid(logits)[0].numpy()

    def appliquer(self, ev, comps, infos):
        """infos : décisions des règles (référence). Retourne les infos finales."""
        D = descripteurs(self.F, self.proba, comps, ev)
        if self.mode == "regles":
            if self.trace is not None and ev.tick % C.EVAL["PERIODE_ENVOI"] == 0:
                for d, f in zip(D, infos):
                    self.trace.append({"d": d, "score": f["score"], "besoin": f["besoin"],
                                       "risque": f["risque"],
                                       "alerte": f["risque"] >= C.EVAL["SEUIL_ALERTE"]})
            return infos
        if self.mode == "echantillon":
            with torch.no_grad():
                o = self.tetes(torch.from_numpy(D))
                db, da, ds = lois(o, self.temp, self.sigma_score)
                b, a, sl = db.sample(), da.sample(), ds.sample()
                lp = (db.log_prob(b) + da.log_prob(a) + ds.log_prob(sl)).numpy()
                score = np.expm1(np.clip(sl.numpy(), 0.0, 7.0))
                besoin, alerte = b.numpy() + 1, a.numpy()
                risque = torch.sigmoid(o[:, 6]).numpy()
            if self.trace is not None:
                for i in range(len(D)):
                    self.trace.append({"d": D[i], "b": int(b[i]), "a": float(a[i]),
                                       "sl": float(sl[i]), "lp": float(lp[i]), "t": ev.tick})
        else:
            score, besoin, alerte, risque = self.tetes.decider(D)
        menaces = ev._menaces_appris(comps)
        for i, f in enumerate(infos):
            f["score"] = float(score[i])
            f["besoin"] = int(besoin[i])
            f["risque"] = float(risque[i])
            f["alerte"] = float(alerte[i])
            f["maison"] = menaces.get(i, (0.0, None))[1]
        return infos

    @staticmethod
    def charger(chemin_tetes, chemin_predicteur, mode="appris"):
        pred = PredicteurFeu.charger(chemin_predicteur)
        d = torch.load(chemin_tetes, map_location="cpu")
        tetes = TetesFoyer(d["d_in"], d["h"])
        tetes.load_state_dict(d["etat"])
        return PolitiqueEvaluateur(pred, tetes, mode=mode)

    @staticmethod
    def sauver_tetes(tetes, chemin):
        os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
        torch.save({"d_in": tetes.d_in, "h": tetes.h, "etat": tetes.state_dict()}, chemin)