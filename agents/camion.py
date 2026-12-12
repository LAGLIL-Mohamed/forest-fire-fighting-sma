"""Camion : mission = FOYER (C1), position d'arrosage côté sûr (C2), claims entre
camions (C3), bord d'abord (C4), mode autonome (C5), recharge anticipée avec
choix base/lac/ravitailleur (C6, R5), réaffectation (C7), danger (C9)."""
import config as C
from agents.navigation import MemoireLocale, prochain_pas, cheb

CAPACITE_MAX          = 100.0
CONSO_EAU             = 10.0
DEGATS_ARROSAGE       = 20.0
SEUIL_EAU_PROPOSITION = 20.0
DISTANCE_MAX_MISSION  = 25
SEUIL_EAU_REPRISE     = 50.0
SEUIL_EAU_REPLI       = 50.0
SEUIL_REPRISE_MISSION = 60.0
SEUIL_EAU_ANTICIPE    = 40.0
PORTEE_ARROSAGE   = 2
RAYON_PERCEPTION  = 2
PATIENCE_BLOCAGE  = 12
PERIODE_REQUEST_EAU = 5
DELAI_ATTENTE_EAU   = 15
TEMPS_DIRECT_MAX    = 12
TAUX_BASE = C.CAMION["TAUX_RECHARGE_BASE"]
TAUX_LAC  = C.CAMION["TAUX_RECHARGE_LAC"]
POIDS_EAU_OFFRE = 0.5
AGE_FEU_CONNU = 20
AGE_SIGNAL    = 25
RAYON_ENCHAINE = 10
DUREE_CLAIM = 12
PERIODE_CLAIM = 4
PERIODE_NIVEAU = 6
PERIODE_FLUSH = 3
TIMEOUT_CHEF = 30
DELAI_INATTEIGNABLE = 30
DELAI_IGNORE_ETEINT = 8

ABONNEMENTS  = {"CFP", "INFORM:chef_ping", "CLAIM:camion_claim"}
ABO_AUTONOME = {"INFORM:front", "INFORM:nouvelles_cases"}


class Camion:
    def __init__(self, camion_id, x, y, taille, base_position, bus=None,
                 lac_position=None):
        self.id = camion_id
        self.taille = taille
        self.x, self.y = x, y
        self.base_position = base_position
        self.lac_position = lac_position
        self.bus = bus
        if self.bus is not None:
            self.bus.enregistrer_agent(self.id, ABONNEMENTS)

        self.tick = 0
        self.etat = "DISPONIBLE"
        self.eau = CAPACITE_MAX
        self.capacite_max = CAPACITE_MAX

        self.cible = None              # case en cours d'arrosage (cell)
        self.stand = None              # case d'où l'on arrose
        self.foyer = None              # {"id", "centre"}
        self.chef_id = None
        self.propositions = {}
        self.derniere_case = None
        self._nb_eteintes_mission = 0

        self.feux_connus = {}          # cell -> tick (mémoire du foyer)
        self.feux_signales = {}        # mode autonome (drones)
        self.eteintes_recent = {}
        self.inatteignables = {}
        self.claims_autres = {}        # cell -> (émetteur, expire)
        self.pos_autres = {}           # émetteur -> (pos, stand, tick)
        self._conflit = False
        self._eteintes_buf = []

        self.memoire = MemoireLocale()
        self.meilleure_distance = 0
        self.sans_progres = 0
        self.tick_demande_eau = None
        self.source = "base"
        self.portee_lac = 3
        self.tick_chef = 0
        self.autonome = False

        self.terrain_local, self.feux_locaux = {}, {}
        self.messages_sortants = []
        # métriques (T6, C10)
        self.nb_replans = 0
        self.nb_cases_eteintes = 0
        self.ticks_intervention = 0
        self.distance_parcourue = 0

    # ================================================================
    #  Perception
    # ================================================================
    def _percevoir(self, env):
        p = env.percevoir(self.x, self.y, RAYON_PERCEPTION)
        self.terrain_local = p["terrain"]
        self.feux_locaux = p["feux"]
        self.memoire.maj(p, self.tick)

    def _sur_base(self):
        return self.terrain_local.get((self.x, self.y)) == 4

    def _eau_adjacente(self):
        return any(self.terrain_local.get((self.x + dx, self.y + dy)) == 3
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1))

    def _maj_feux(self):
        for c in self.terrain_local:
            if c in self.feux_locaux:
                self.feux_connus[c] = self.tick
            else:
                self.feux_connus.pop(c, None)
        for c in [c for c, t in self.feux_connus.items()
                  if self.tick - t > AGE_FEU_CONNU and c != self.cible]:
            del self.feux_connus[c]

    def _purger(self):
        for c in [c for c, (s, e) in self.claims_autres.items() if e <= self.tick]:
            del self.claims_autres[c]
        for c in [c for c, t in self.inatteignables.items() if t <= self.tick]:
            del self.inatteignables[c]
        for c in [c for c, t in self.eteintes_recent.items() if self.tick - t > 30]:
            del self.eteintes_recent[c]
        for c in [c for c, t in self.feux_signales.items() if self.tick - t > AGE_SIGNAL]:
            del self.feux_signales[c]
        for k in [k for k, v in self.pos_autres.items() if self.tick - v[2] > 8]:
            del self.pos_autres[k]

    # ================================================================
    #  Messages
    # ================================================================
    def _envoyer(self, performative, receiver, content):
        self.messages_sortants.append({
            "performative": performative, "sender": self.id, "receiver": receiver,
            "content": content, "timestamp": self.tick})

    def _lire_messages(self):
        if self.bus is None:
            return
        for msg in self.bus.recevoir(self.id):
            self._traiter_message(msg)

    def _chef_vivant(self, sender):
        self.tick_chef = self.tick
        self.chef_id = sender
        if self.autonome:
            self.autonome = False
            self.feux_signales.clear()
            if self.bus is not None:
                self.bus.retirer_abonnements(self.id, ABO_AUTONOME)

    def _traiter_message(self, msg):
        perf = msg.get("performative")
        content = msg.get("content", {}) or {}
        sender = msg.get("sender")
        t = content.get("type")
        if perf == "CFP":
            self._chef_vivant(sender)
            self._repondre_cfp(sender, content)
        elif perf == "ACCEPT-PROPOSAL":
            self._chef_vivant(sender)
            self._accepter_mission(sender, content)
        elif perf == "REJECT-PROPOSAL":
            self.propositions.pop(content.get("foyer"), None)
        elif perf == "INFORM":
            if t == "ravitaillement":
                self._recevoir_eau(float(content.get("quantite", 0.0)))
            elif t == "chef_ping":
                self._chef_vivant(sender)
                self._envoyer("INFORM", sender, {"type": "presence",
                                                 "etat": self.etat, "eau": self.eau})
            elif t == "foyer_maj":
                self._chef_vivant(sender)
                self._maj_foyer(content)
            elif t == "reaffectation":
                self._chef_vivant(sender)
                self._reaffecter(content)
            elif t in ("front", "nouvelles_cases") and self.autonome:
                for c in content.get("front" if t == "front" else "cases", {}):
                    self.feux_signales[tuple(c)] = self.tick
        elif perf == "CLAIM" and t == "camion_claim":
            self._recevoir_claim(sender, content)

    def _repondre_cfp(self, chef, content):
        fid = content.get("foyer")
        bord = [tuple(c) for c in content.get("bord", ())] or \
               ([tuple(content["centre"])] if content.get("centre") else [])
        if not bord:
            return
        pos = (self.x, self.y)
        dist = min(cheb(pos, c) for c in bord)
        if self.etat != "DISPONIBLE":
            raison = "Occupé"
        elif self.eau <= SEUIL_EAU_PROPOSITION:
            raison = "Pas d'eau"
        elif dist >= DISTANCE_MAX_MISSION:
            raison = "Trop loin"
        else:
            raison = None
        if raison is not None:
            self._envoyer("REFUSE", chef, {"foyer": fid, "raison": raison})
            return
        cout = dist + POIDS_EAU_OFFRE * (self.capacite_max - self.eau) / CONSO_EAU
        self.propositions[fid] = chef
        self._envoyer("PROPOSE", chef, {
            "foyer": fid, "cell": min(bord, key=lambda c: (cheb(pos, c), c)),
            "position": pos, "distance": dist, "cout": cout, "eau": self.eau})

    def _adopter_foyer(self, fid, content):
        centre = content.get("centre")
        self.foyer = {"id": fid, "centre": tuple(centre) if centre else None}
        self.feux_connus = {tuple(c): self.tick for c in content.get("cases", ())}
        self.cible = self.stand = self.derniere_case = None
        self._nb_eteintes_mission = 0

    def _accepter_mission(self, chef, content):
        fid = content.get("foyer")
        if self.etat != "DISPONIBLE" or self.eau <= 0:
            self._envoyer("REFUSE", chef, {"foyer": fid, "raison": "Occupé"})
            return
        self.propositions.clear()
        self._adopter_foyer(fid, content)
        if self._choisir_cible_foyer():
            self.etat = "EN_ROUTE"
        else:
            self._abandonner("Inatteignable")

    def _maj_foyer(self, content):
        if self.foyer is None or content.get("foyer") != self.foyer["id"]:
            return
        for c in content.get("cases", ()):
            c = tuple(c)
            if self.tick - self.eteintes_recent.get(c, -99) < DELAI_IGNORE_ETEINT:
                continue
            self.feux_connus[c] = self.tick

    def _reaffecter(self, content):
        if self.foyer is None:
            return
        self._adopter_foyer(content.get("foyer"), content)
        if self.etat in ("EN_ROUTE", "INTERVENTION"):
            if self._choisir_cible_foyer():
                self.etat = "EN_ROUTE"
            else:
                self._terminer_mission()

    def _recevoir_eau(self, quantite):
        self.eau = min(self.capacite_max, self.eau + quantite)
        if self.etat in ("DEMANDE_EAU", "RECHARGE") and self.eau > SEUIL_EAU_REPRISE:
            self.tick_demande_eau = None
            if self.foyer is not None:
                self._reprendre_foyer()
            else:
                self.etat = "DISPONIBLE"

    # ---------------- Claims entre camions (C3) ----------------
    def _envoyer_claim(self):
        self._envoyer("CLAIM", "broadcast", {
            "type": "camion_claim", "cell": self.cible, "stand": self.stand,
            "expire": self.tick + DUREE_CLAIM, "pos": (self.x, self.y)})

    def _recevoir_claim(self, sender, content):
        cell = tuple(content.get("cell", ()))
        if len(cell) != 2:
            return
        pos = tuple(content.get("pos", ()))
        stand = tuple(content["stand"]) if content.get("stand") else None
        self.claims_autres[cell] = (sender, content.get("expire", 0))
        self.pos_autres[sender] = (pos, stand, self.tick)
        if self.cible == cell and len(pos) == 2:
            if (cheb(pos, cell), sender) < (cheb((self.x, self.y), cell), self.id):
                self._conflit = True

    def _revendiquee(self, c):
        r = self.claims_autres.get(c)
        return r is not None and r[0] != self.id and r[1] > self.tick

    def _cases_autres(self):
        s = {v[0] for v in self.pos_autres.values() if len(v[0]) == 2}
        s.update(v[1] for v in self.pos_autres.values() if v[1])
        return s

    # ================================================================
    #  Choix de cible et de position d'arrosage
    # ================================================================
    def _voisins8(self, c):
        return [(c[0] + dx, c[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                if dx or dy]

    def _est_bord(self, c):
        """C4 : case en contact avec une zone non brûlée (atteignable)."""
        return any(0 <= n[0] < self.taille and 0 <= n[1] < self.taille
                   and n not in self.feux_connus and self.memoire.terrain.get(n) != 3
                   for n in self._voisins8(c))

    def _cotes_en_feu(self, p):
        """C9 : nb de directions cardinales avec feu à <= 2 cases (encerclement)."""
        n = 0
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if any((p[0] + k * dx, p[1] + k * dy) in self.feux_connus for k in (1, 2)):
                n += 1
        return n

    def _position_arrosage(self, cible):
        """C2 : case côté non brûlé, à portée, jamais coincée entre deux feux."""
        bloq = self.memoire.bloquees(self.tick)
        occ = self._cases_autres()
        me = (self.x, self.y)
        meilleur = None
        for dx in range(-PORTEE_ARROSAGE, PORTEE_ARROSAGE + 1):
            for dy in range(-PORTEE_ARROSAGE, PORTEE_ARROSAGE + 1):
                p = (cible[0] + dx, cible[1] + dy)
                if not (0 <= p[0] < self.taille and 0 <= p[1] < self.taille):
                    continue
                if p in bloq or p in self.feux_connus or p in occ:
                    continue
                adj = sum(1 for n in self._voisins8(p) if n in self.feux_connus)
                cotes = self._cotes_en_feu(p)
                t = self.memoire.terrain.get(p)
                cout = (cheb(me, p) + 2.0 * adj + 1.5 * cotes
                        - (2.0 if t == 0 else 0.0) + (4.0 if cotes >= 3 else 0.0))
                if meilleur is None or (cout, p) < meilleur[0]:
                    meilleur = ((cout, p), p)
        return meilleur[1] if meilleur else None

    def _choisir_cible_foyer(self):
        """Enchaîne les cases du foyer sans repasser par le Chef (C1)."""
        me = (self.x, self.y)
        self.cible = self.stand = None
        ref = self.derniere_case
        cands = [c for c in self.feux_connus
                 if self.inatteignables.get(c, 0) <= self.tick
                 and not self._revendiquee(c)
                 and (ref is None or cheb(ref, c) <= RAYON_ENCHAINE)]
        bord = [c for c in cands if self._est_bord(c)]
        if bord:
            cands = bord

        def cle(c):
            vois = sum(1 for n in self._voisins8(c) if self._revendiquee(n))
            return (cheb(me, c) + 4 * vois, c)

        for c in sorted(cands, key=cle)[:6]:
            stand = self._position_arrosage(c)
            if stand is not None:
                self.cible, self.stand = c, stand
                self.meilleure_distance = cheb(me, stand)
                self.sans_progres = 0
                self._envoyer_claim()
                return True
        return False

    # ================================================================
    #  Déplacement
    # ================================================================
    def _avancer_vers(self, target, portee=0):
        bloquees = self.memoire.bloquees(self.tick)
        pas = prochain_pas((self.x, self.y), target, self.taille, bloquees,
                           portee, penalisees=self._cases_autres())
        if pas is None:
            return False
        self.x, self.y = pas
        self.distance_parcourue += 1
        return True

    # ================================================================
    #  Machine à états
    # ================================================================
    def etape(self, env):
        self.tick += 1
        self._lire_messages()
        self._percevoir(env)
        self._maj_feux()
        self._purger()
        if not self.autonome and self.tick - self.tick_chef > TIMEOUT_CHEF:
            self.autonome = True                      # C5
            if self.bus is not None:
                self.bus.ajouter_abonnements(self.id, ABO_AUTONOME)

        if self.etat in ("EN_ROUTE", "INTERVENTION") and \
                (self._conflit or self.cible is None):
            self._conflit = False
            self.nb_replans += 1
            if self.foyer is not None and self._choisir_cible_foyer():
                self.etat = "EN_ROUTE"
            else:
                self._terminer_mission()
        self._conflit = False

        if   self.etat == "DISPONIBLE":   self._etat_disponible()
        elif self.etat == "EN_ROUTE":     self._etat_en_route()
        elif self.etat == "INTERVENTION": self._etat_intervention(env)
        elif self.etat == "DEMANDE_EAU":  self._etat_demande_eau()
        elif self.etat == "RECHARGE":     self._etat_recharge()
        self._emissions()
        msgs, self.messages_sortants = self.messages_sortants, []
        return msgs

    def _emissions(self):
        if self.cible is not None and self.tick % PERIODE_CLAIM == 0:
            self._envoyer_claim()
        if self.foyer is not None and self.tick % PERIODE_NIVEAU == 0 \
                and self.eau < 70.0:                       # R1 : annonce du niveau
            ref = self.cible or self.foyer.get("centre") or (self.x, self.y)
            self._envoyer("INFORM", "broadcast", {
                "type": "niveau_eau", "position": (self.x, self.y), "eau": self.eau,
                "capacite": self.capacite_max, "foyer": ref})
        if self._eteintes_buf and self.tick % PERIODE_FLUSH == 0:
            self._flush_eteintes()

    def _flush_eteintes(self):
        if self._eteintes_buf and self.chef_id is not None:
            self._envoyer("INFORM", self.chef_id, {
                "type": "feu_eteint", "cells": list(self._eteintes_buf),
                "foyer": self.foyer["id"] if self.foyer else None})
        self._eteintes_buf = []

    def _etat_disponible(self):
        if self._sur_base():
            if self.eau < self.capacite_max:
                self.eau = min(self.capacite_max, self.eau + TAUX_BASE)
        elif self.eau < SEUIL_EAU_REPLI:
            self.source, _ = self._choisir_source()
            self.etat = "RECHARGE"
            return
        if self.autonome and self.eau > SEUIL_EAU_PROPOSITION:
            self._mission_autonome()

    def _mission_autonome(self):
        """C5 : sans Chef, on rejoint le feu connu le plus proche et on le signale."""
        src = {c: t for c, t in self.feux_signales.items()}
        src.update(self.feux_connus)
        me = (self.x, self.y)
        cands = [c for c in src if not self._revendiquee(c)]
        if not cands:
            return
        c0 = min(cands, key=lambda c: (cheb(me, c), c))
        self.foyer = {"id": f"auto_{self.id}", "centre": c0}
        self.feux_connus = {c: self.tick for c in cands}
        self.derniere_case = None
        self._nb_eteintes_mission = 0
        if self._choisir_cible_foyer():
            self.etat = "EN_ROUTE"
            if self.chef_id is not None:
                self._envoyer("INFORM", self.chef_id, {"type": "feu_signale", "cell": c0})
        else:
            self.foyer = None

    def _etat_en_route(self):
        pos = (self.x, self.y)
        if cheb(pos, self.cible) <= RAYON_PERCEPTION and self.cible not in self.feux_locaux:
            self._case_traitee(self.cible, eteinte=False)
            return
        if self.stand is None or self.stand in self.feux_connus:
            self.stand = self._position_arrosage(self.cible)
            if self.stand is None:
                self._cible_inatteignable()
                return
        if pos == self.stand:
            self.etat = "INTERVENTION"
            return
        d = cheb(pos, self.stand)
        if d < self.meilleure_distance:
            self.meilleure_distance, self.sans_progres = d, 0
        else:
            self.sans_progres += 1
        if self.sans_progres >= PATIENCE_BLOCAGE:
            self._cible_inatteignable()
            return
        if not self._avancer_vers(self.stand) and cheb(pos, self.cible) <= PORTEE_ARROSAGE:
            self.etat = "INTERVENTION"

    def _etat_intervention(self, env):
        if cheb((self.x, self.y), self.cible) > PORTEE_ARROSAGE:
            self.etat = "EN_ROUTE"
            return
        if self.cible not in self.feux_locaux:
            self._case_traitee(self.cible, eteinte=False)
            return
        if self.eau <= 0:
            self._entrer_demande_eau()
            return
        conso = min(CONSO_EAU, self.eau)
        reste = env.eteindre(self.cible[0], self.cible[1],
                             DEGATS_ARROSAGE * conso / CONSO_EAU)
        self.eau = max(0.0, self.eau - conso)
        self.ticks_intervention += 1
        if reste <= 0:
            self._case_traitee(self.cible, eteinte=True)
        elif self.eau <= 0:
            self._entrer_demande_eau()

    def _case_traitee(self, cell, eteinte):
        self.feux_connus.pop(cell, None)
        self.eteintes_recent[cell] = self.tick
        self.derniere_case = cell
        if eteinte:
            self._eteintes_buf.append(cell)
            self._nb_eteintes_mission += 1
            self.nb_cases_eteintes += 1
        self.cible = self.stand = None
        if self.eau < SEUIL_EAU_ANTICIPE and self.feux_connus:    # C6
            self._entrer_demande_eau()
            return
        self._reprendre_foyer()

    def _reprendre_foyer(self):
        if self.foyer is not None and self._choisir_cible_foyer():
            self.etat = "INTERVENTION" if self.stand == (self.x, self.y) else "EN_ROUTE"
        else:
            self._terminer_mission()

    def _cible_inatteignable(self):
        self.inatteignables[self.cible] = self.tick + DELAI_INATTEIGNABLE
        self.nb_replans += 1
        if self._choisir_cible_foyer():
            self.etat = "EN_ROUTE"
        elif self._nb_eteintes_mission > 0:
            self._terminer_mission()
        else:
            self._abandonner("Inatteignable")

    # ---------------- Eau (C6, R5) ----------------
    def _choisir_source(self):
        """Base, lac ou ravitailleur : on choisit selon le temps estimé."""
        pos = (self.x, self.y)
        manque = self.capacite_max - self.eau
        opts = [("base", cheb(pos, self.base_position) + manque / TAUX_BASE)]
        if self.lac_position is not None:
            opts.append(("lac", max(0, cheb(pos, self.lac_position) - 3) + manque / TAUX_LAC))
        return min(opts, key=lambda o: o[1])

    def _entrer_demande_eau(self):
        self.etat = "DEMANDE_EAU"
        self.tick_demande_eau = self.tick
        self._demander_eau()
        src, temps = self._choisir_source()
        if temps <= TEMPS_DIRECT_MAX:        # source proche : inutile d'attendre
            self._passer_recharge(src)

    def _passer_recharge(self, src=None):
        self.source = src or self._choisir_source()[0]
        self.portee_lac = 3
        self.etat = "RECHARGE"

    def _etat_demande_eau(self):
        attente = self.tick - self.tick_demande_eau
        if attente >= DELAI_ATTENTE_EAU:
            self._passer_recharge()
        elif attente > 0 and attente % PERIODE_REQUEST_EAU == 0:
            self._demander_eau()

    def _etat_recharge(self):
        if self.source == "lac" and self.lac_position is not None:
            taux = TAUX_LAC
            if not self._eau_adjacente():
                if not self._avancer_vers(self.lac_position, self.portee_lac):
                    self.portee_lac = max(1, self.portee_lac - 1)
                return
        else:
            taux = TAUX_BASE
            if not self._sur_base():
                self._avancer_vers(self.base_position)
                return
        self.eau = min(self.capacite_max, self.eau + taux)
        if self.eau >= self.capacite_max or \
                (self.foyer is not None and self.eau >= SEUIL_REPRISE_MISSION):
            if self.foyer is not None:
                self._reprendre_foyer()
            else:
                self.etat = "DISPONIBLE"

    def _demander_eau(self):
        self._envoyer("REQUEST", "broadcast", {
            "type": "eau", "position": (self.x, self.y),
            "eau": self.eau, "capacite": self.capacite_max})

    # ---------------- Fin de mission ----------------
    def _terminer_mission(self):
        self._flush_eteintes()
        if self.foyer is not None and self.chef_id is not None:
            self._envoyer("INFORM", self.chef_id, {"type": "libre", "foyer": self.foyer["id"]})
        self.foyer = self.cible = self.stand = self.derniere_case = None
        self.feux_connus.clear()
        self.etat = "DISPONIBLE"

    def _abandonner(self, raison):
        self._flush_eteintes()
        if self.foyer is not None and self.chef_id is not None:
            self._envoyer("REFUSE", self.chef_id,
                          {"foyer": self.foyer["id"], "raison": raison})
        self.foyer = self.cible = self.stand = self.derniere_case = None
        self.feux_connus.clear()
        self.etat = "DISPONIBLE"

    def get_log_info(self):
        cible = f"{self.cible}" if self.cible is not None else "None"
        fid = self.foyer["id"] if self.foyer else "-"
        return (f"  -> {self.id} | Pos:({self.x:2d},{self.y:2d}) "
                f"| {self.etat:12s} | Eau:{self.eau:5.1f} | Foyer:{fid:>8s} "
                f"| Cible:{cible:>10s}{' | AUTONOME' if self.autonome else ''}")