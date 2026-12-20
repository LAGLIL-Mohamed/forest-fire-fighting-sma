"""Évaluateur : fusionne les témoignages des drones, regroupe les cases en
FOYERS (E1), score avec vent / croissance / confiance (E2, E7), journalise (E9)."""
import math
from collections import deque

import numpy as np

import config as C
from rl.obs_evaluateur import observation

P = C.EVAL
ABONNEMENTS = {"INFORM:front", "INFORM:nouvelles_cases",
               "INFORM:feux_disparus", "INFORM:maisons", "INFORM:meteo"}


def _cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


class Evaluateur:
    def __init__(self, agent_id="Evaluateur_1", bus=None, chef_id="Chef_1", predicteur=None,
                 fusion="max", cerveau=None):
        self.id = agent_id
        self.bus = bus
        self.chef_id = chef_id
        if self.bus is not None:
            self.bus.enregistrer_agent(self.id, ABONNEMENTS)

        self.zones_prioritaires = {}      # cell -> {type, intensite, vu}
        self._eteintes = {}
        self._a_envoye_non_vide = False
        self.tick = 0
        self.vent = ((1, 0), 0.5)
        self.maisons = set()
        self._foyers_prec = {}
        self._cpt_foyer = 0
        self._hist = {}
        self._connus = set()
        self.foyers = []
        self.journal = deque(maxlen=200)

        # Carte connue (E10) : relief + terrain de base fournis au départ ;
        # humidité, terrain observé et pluie reçus des drones (message "meteo").
        self.altitude = None
        self.terrain = None           # 0 cendre, 1 forêt, 2 maison, 3 eau, 4 base
        self.humidite = None          # dernière humidité reçue (NaN = jamais vue)
        self.hum_vu = None            # tick de cette observation
        self.pluie = False
        self.hist_int = deque(maxlen=4)   # cartes d'intensité connue, tous les PERIODE_ENVOI ticks

        # Prédicteur de feu appris (rl/cerveau_evaluateur.PredicteurFeu) ; None = risque des règles.
        self.predicteur = predicteur
        self.fusion = fusion          # "max" : max(règles, CNN) ; "cnn" : CNN seul
        self.proba = None             # dernière carte (T, T) : probabilité de brûler dans ~15 ticks
        # Cerveau appris (rl/agent_evaluateur.PolitiqueEvaluateur) : score, besoin, risque et
        # alertes viennent du modèle. None = règles d'origine.
        self.cerveau = cerveau
        if cerveau is not None:
            cerveau.reinit()

    # ------------------------------------------------------------
    def _type_zone(self, cell, terrain, env):
        t = terrain.get(cell)
        if t is None and env is not None:
            t = int(env.type_terrain[cell[1], cell[0]])
        return {2: "MAISON", 1: "FORET"}.get(t)

    def etape(self, env, messages_recus):
        self.tick += 1
        changement = False
        if self.altitude is None and env is not None:
            self._charger_carte(env)
        for msg in messages_recus:
            if msg.get("performative") != "INFORM":
                continue
            content = msg.get("content", {}) or {}
            t = content.get("type")
            if t in ("nouvelles_cases", "front"):
                v = content.get("vent")
                if v:
                    self.vent = (tuple(v["dir"]), float(v["force"]))
                cases = content.get("cases" if t == "nouvelles_cases" else "front", {})
                terrain = content.get("terrain", {}) or {}
                for cell, intensite in cases.items():
                    cell = tuple(cell)
                    if intensite <= 0 or self._eteintes.get(cell, -1) > self.tick:
                        continue
                    typ = self._type_zone(cell, terrain, env)
                    if typ is None:
                        continue
                    z = self.zones_prioritaires.get(cell)
                    if z is None:
                        changement = True
                        self.zones_prioritaires[cell] = {
                            "type": typ, "intensite": float(intensite), "vu": self.tick}
                    else:
                        z.update(type=typ, intensite=float(intensite), vu=self.tick)
            elif t == "maisons":
                self.maisons.update(tuple(c) for c in content.get("cases", ()))
            elif t == "meteo":
                self._recevoir_meteo(content)
            elif t == "feux_disparus":
                for cell in content.get("cases", ()):
                    if self.zones_prioritaires.pop(tuple(cell), None) is not None:
                        changement = True
            elif t == "feu_eteint":
                cells = content.get("cells") or [content.get("cell", ())]
                for cell in cells:
                    cell = tuple(cell)
                    self._eteintes[cell] = self.tick + P["DELAI_IGNORE_ETEINT"]
                    if self.zones_prioritaires.pop(cell, None) is not None:
                        changement = True

        for cell in [c for c, z in self.zones_prioritaires.items()
                     if self.tick - z["vu"] > P["TTL_ZONE"]]:
            del self.zones_prioritaires[cell]
            changement = True
        for cell in [c for c, e in self._eteintes.items() if e <= self.tick]:
            del self._eteintes[cell]

        # Historique puis prédiction AVANT l'envoi (l'historique ne sert qu'au prédicteur :
        # sans prédicteur, le comportement est identique aux règles d'origine).
        if self.altitude is not None and self.tick % P["PERIODE_ENVOI"] == 0:
            self.hist_int.append(self._carte_intensite())
            self._predire()
        if (changement or self.tick % P["PERIODE_ENVOI"] == 0) and \
                (self.zones_prioritaires or self._a_envoye_non_vide):
            self._envoyer_priorites()

    # ------------------------------------------------------------
    def _charger_carte(self, env):
        """Carte de la forêt connue dès le départ : relief + terrain de base."""
        T = env.taille
        self.altitude = env.altitude.astype(np.float32).copy()
        self.terrain = env.type_terrain.copy()
        self.humidite = np.full((T, T), np.nan, dtype=np.float32)
        self.hum_vu = np.full((T, T), -1, dtype=int)

    def _recevoir_meteo(self, content):
        if self.humidite is None:
            return
        self.pluie = bool(content.get("pluie", False))
        ter = content.get("terrain", {}) or {}
        for cell, h in (content.get("humidite", {}) or {}).items():
            x, y = cell
            self.humidite[y, x] = h
            self.hum_vu[y, x] = self.tick
            t = ter.get(cell)
            if t is not None and t >= 0:
                self.terrain[y, x] = t

    def _predire(self):
        """Prédicteur appris : probabilité de brûler pour chaque case (carte CONNUE uniquement)."""
        if self.cerveau is not None:
            self.cerveau.preparer(self)
            self.proba = self.cerveau.proba
            return
        if self.predicteur is None:
            return
        if not self.zones_prioritaires:
            self.proba = None
            return
        self.proba = self.predicteur.predire(observation(self)[None])[0]

    def _menaces_appris(self, comps):
        """Menace des maisons par le prédicteur : {indice de composante: (risque, maison)}.
        Le risque est la probabilité prédite (calibrée) qu'une maison brûle ; elle est attribuée
        au foyer connu le plus proche (la géométrie sert seulement à désigner le foyer)."""
        res = {}
        for h in self.maisons:
            x, y = h
            if self.terrain[y, x] != 2 or h in self.zones_prioritaires:
                continue
            p = float(self.proba[y, x])
            _, i = min((min(_cheb(c, h) for c in comp), i) for i, comp in enumerate(comps))
            if p > res.get(i, (0.0, None))[0]:
                res[i] = (p, h)
        return res

    def _carte_intensite(self):
        m = np.zeros(self.altitude.shape, dtype=np.float32)
        for (x, y), z in self.zones_prioritaires.items():
            m[y, x] = z["intensite"]
        return m

    def _composantes(self):
        restant = set(self.zones_prioritaires)
        comps = []
        while restant:
            s = restant.pop()
            comp, pile = {s}, [s]
            while pile:
                x, y = pile.pop()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        n = (x + dx, y + dy)
                        if n in restant:
                            restant.discard(n)
                            comp.add(n)
                            pile.append(n)
            comps.append(comp)
        comps.sort(key=len, reverse=True)
        return comps

    def _risque_maisons(self, bord):
        """Menace sur les maisons : (risque, maison la plus menacée)."""
        if not self.maisons or not bord:
            return 0.0, None
        (vx, vy), force = self.vent
        R = P["RAYON_MENACE"]
        meilleur, maison = 0.0, None
        for h in self.maisons:
            d, near = min((_cheb(c, h), c) for c in bord)
            if d == 0 or d > R:
                continue
            prox = 1.0 - d / R
            ux, uy = h[0] - near[0], h[1] - near[1]
            n = math.hypot(ux, uy) or 1.0
            align = max(0.0, (ux * vx + uy * vy) / n)
            r = prox * (P["MENACE_BASE"] + (1 - P["MENACE_BASE"]) * force * align)
            if r > meilleur:
                meilleur, maison = r, h
        return meilleur, maison
    
    def _info_foyer(self, fid, comp, menace=None):
        zones = self.zones_prioritaires
        n = len(comp)
        intens = sum(zones[c]["intensite"] for c in comp)
        centre = (int(round(sum(c[0] for c in comp) / n)),
                  int(round(sum(c[1] for c in comp) / n)))
        nb_maisons = sum(1 for c in comp if zones[c]["type"] == "MAISON")
        bord = [c for c in comp if any(
            (c[0] + dx, c[1] + dy) not in comp
            for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)]
        age = sum(self.tick - zones[c]["vu"] for c in comp) / n
        confiance = max(P["CONFIANCE_MIN"], 1.0 - age / P["TTL_ZONE"])

        hist = self._hist.setdefault(fid, deque(maxlen=4))
        hist.append((self.tick, n))
        croissance = (max(0, n - hist[0][1]) / max(1, hist[0][1])
                      if len(hist) > 1 else 0.0)
        regles = self._risque_maisons(bord)
        if menace is None:
            risque, maison = regles
        elif self.fusion == "max":
            risque, maison = max(regles, menace, key=lambda t: t[0])
        else:
            risque, maison = menace

        if nb_maisons:
            s = P["SCORE_MAISON"] + P["POIDS_MAISONS_FEU"] * (nb_maisons - 1)
        else:
            s = P["SCORE_FORET"] + P["POIDS_TAILLE"] * n
        s += P["POIDS_INTENSITE"] * intens / n
        s += P["POIDS_MENACE"] * risque + P["POIDS_CROISSANCE"] * min(1.0, croissance)
        s *= 0.5 + 0.5 * confiance

        besoin = max(1, min(P["MAX_CAMIONS_FOYER"], math.ceil(
            intens / (P["DEGATS_PAR_TICK"] * P["HORIZON_EXTINCTION"]))))
        if fid not in self._connus:
            self._connus.add(fid)
            self.journal.append(
                f"t{self.tick}: foyer {fid} créé taille={n} score={s:.0f} "
                f"risque={risque:.2f} conf={confiance:.2f} besoin={besoin}")
        return {"id": fid, "centre": centre, "taille": n, "intensite": intens,
                "score": s, "type": "MAISON" if nb_maisons else "FORET",
                "cases": sorted(comp)[:P["MAX_CASES_PAR_FOYER"]],
                "bord": sorted(bord)[:P["MAX_CASES_PAR_FOYER"]],
                "besoin": besoin, "risque": risque, "maison": maison,
                "croissance": croissance, "confiance": confiance}

    def _construire_foyers(self):
        prec, utilises, attribues = self._foyers_prec, set(), []
        for comp in self._composantes():
            meilleur, mo = None, 0
            for fid, cells in prec.items():
                if fid in utilises:
                    continue
                o = len(comp & cells)
                if o > mo:
                    meilleur, mo = fid, o
            if meilleur is None:
                self._cpt_foyer += 1
                meilleur = f"F{self._cpt_foyer}"
            utilises.add(meilleur)
            attribues.append((meilleur, comp))
        self._foyers_prec = {fid: set(c) for fid, c in attribues}
        for fid in [f for f in self._hist if f not in self._foyers_prec]:
            del self._hist[fid]
        if self.cerveau is not None and self.cerveau.pret() and attribues:
            # règles calculées pour référence (étiquettes d'imitation) ; le cerveau en décide
            infos = [self._info_foyer(fid, comp) for fid, comp in attribues]
            return self.cerveau.appliquer(self, [comp for _, comp in attribues], infos)
        menaces = None
        if self.predicteur is not None and self.proba is not None and attribues:
            menaces = self._menaces_appris([comp for _, comp in attribues])
        return [self._info_foyer(fid, comp, None if menaces is None else menaces.get(i, (0.0, None)))
                for i, (fid, comp) in enumerate(attribues)]

    def _envoyer_priorites(self):
        if not self.bus:
            return
        foyers = sorted(self._construire_foyers(),
                        key=lambda f: (-f["score"], f["id"]))[:P["MAX_FOYERS"]]
        self.foyers = foyers
        self._a_envoye_non_vide = bool(foyers)
        self.bus.envoyer({
            "performative": "INFORM", "sender": self.id, "receiver": self.chef_id,
            "content": {"type": "priorites", "foyers": foyers},
            "timestamp": self.tick})
        if self.cerveau is not None and self.cerveau.mode != "regles":
            menaces = sorted((f for f in foyers if f.get("alerte", 0.0) > 0.5
                              and f.get("maison") is not None),
                             key=lambda f: -f["alerte"])[:P["MAX_ALERTES"]]
        else:
            menaces = sorted((f for f in foyers if f["risque"] >= P["SEUIL_ALERTE"]),
                             key=lambda f: -f["risque"])[:P["MAX_ALERTES"]]
        for f in menaces:
            self.bus.envoyer({
                "performative": "INFORM", "sender": self.id, "receiver": "broadcast",
                "content": {"type": "alerte_maison", "foyer": f["id"], "centre": f["centre"],
                            "cases": f["cases"], "bord": f["bord"][:40],
                            "besoin": f["besoin"], "risque": f["risque"],
                            "maison": f["maison"]},
                "timestamp": self.tick})