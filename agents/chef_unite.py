from collections import defaultdict


# ---------- Paramètres ----------
DELAI_COLLECTE_OFFRES = 2
SCORE_MIN_ALERTE      = {"FORET": 10, "MAISON": 100}
SCORE_MIN_DEFAUT      = 10

PERIODE_RELANCE     = 5
DELAI_ZONE_TERMINEE = 15
DELAI_MAX_MISSION   = 150
MAX_ABANDONS_ZONE   = 3
DELAI_QUARANTAINE   = 60
DELAI_BLACKLIST     = 60

SLOTS_INITIAUX      = 3        # CFP simultanés tant qu'on ne connaît pas les camions


class ChefUnite:
    """Stratège : ne se déplace pas. Reçoit les priorités de l'Évaluateur et
    attribue les missions par Contract Net (CFP -> PROPOSE -> ACCEPT/REJECT).
    Il découvre les camions par leurs réponses et limite le nombre de CFP
    ouverts à ce que la flotte peut absorber (moins de bruit sur le bus)."""

    def __init__(self, chef_id="Chef_1", bus=None, evaluateur_id="Evaluateur_1"):
        self.id  = chef_id
        self.bus = bus
        self.evaluateur_id = evaluateur_id
        if self.bus is not None:
            self.bus.enregistrer_agent(self.id)
        self.tick = 0

        self.priorites        = {}
        self.missions_actives = {}
        self.agents_assignes  = {}
        self.zones_terminees  = {}
        self.messages_sortants = []
        self.camions_connus   = set()   # appris via PROPOSE / REFUSE

        self._derniere_cfp   = {}
        self._tick_assign    = {}
        self._abandons       = defaultdict(int)
        self._blacklist      = {}
        self._quarantaine    = {}

        self.nb_cfp = defaultdict(int)
        self.nb_abandons = 0

    # ================================================================
    def etape(self):
        self.tick += 1
        self._lire_messages()
        self._purger()
        self._lancer_cfp()
        self._attribuer_missions()
        msgs, self.messages_sortants = self.messages_sortants, []
        return msgs

    # ================================================================
    #  Réception
    # ================================================================
    def _lire_messages(self):
        if self.bus is None:
            return
        for msg in self.bus.recevoir(self.id):
            perf    = msg.get("performative")
            content = msg.get("content", {}) or {}
            sender  = msg.get("sender")
            if perf == "INFORM":
                t = content.get("type")
                if t == "priorites":
                    self._maj_priorites(content.get("zones", {}))
                elif t == "feu_eteint":
                    self._zone_eteinte(tuple(content.get("cell", ())))
            elif perf == "PROPOSE":
                self.camions_connus.add(sender)
                self._recevoir_offre(sender, content)
            elif perf == "REFUSE":
                self.camions_connus.add(sender)
                self._recevoir_refus(sender, content)

    def _maj_priorites(self, zones):
        """L'Évaluateur envoie la liste COMPLÈTE : une zone absente ne brûle
        plus. On la retire et on annule son CFP en cours."""
        if isinstance(zones, (list, tuple)):
            zones = {tuple(z["cell"]): z for z in zones}
        nouvelles = {}
        for cell, info in zones.items():
            nouvelles[tuple(cell)] = {"score": info.get("score", 0),
                                      "type":  info.get("type", "FORET")}
        for cell in list(self.priorites):
            if cell not in nouvelles:
                self._annuler_mission(cell)
        self.priorites = nouvelles

    def _recevoir_offre(self, sender, content):
        cell = tuple(content.get("cell", ()))
        mission = self.missions_actives.get(cell)
        if mission is None:
            self._envoyer("REJECT-PROPOSAL", sender, {"cell": cell})
            return
        if any(o["agent"] == sender for o in mission["offres"]):
            return
        distance = content.get("distance", 10 ** 6)
        mission["offres"].append({
            "agent": sender,
            "distance": distance,
            # coût calculé par le camion lui-même (distance + état du réservoir)
            "cout": content.get("cout", distance),
            "eau": content.get("eau", 0.0)})

    def _recevoir_refus(self, sender, content):
        cell = tuple(content.get("cell", ()))
        if self.agents_assignes.get(cell) != sender:
            return
        raison = content.get("raison", "")
        del self.agents_assignes[cell]
        self._tick_assign.pop(cell, None)
        self._derniere_cfp.pop(cell, None)
        self.nb_abandons += 1
        if raison == "Inatteignable":
            self._blacklist[(cell, sender)] = self.tick + DELAI_BLACKLIST
            self._abandons[cell] += 1
            if self._abandons[cell] >= MAX_ABANDONS_ZONE:
                self._quarantaine[cell] = self.tick + DELAI_QUARANTAINE
                self._abandons[cell] = 0

    def _zone_eteinte(self, cell):
        if len(cell) != 2:
            return
        self.zones_terminees[cell] = self.tick
        self.agents_assignes.pop(cell, None)
        self._tick_assign.pop(cell, None)
        self._abandons.pop(cell, None)
        self.priorites.pop(cell, None)
        self._annuler_mission(cell)
        if self.evaluateur_id:
            self._envoyer("INFORM", self.evaluateur_id,
                          {"type": "feu_eteint", "cell": cell})

    def agent_retire(self, agent_id):
        """Un agent a disparu : on libère ses zones."""
        self.camions_connus.discard(agent_id)
        for cell in [c for c, a in self.agents_assignes.items() if a == agent_id]:
            del self.agents_assignes[cell]
            self._tick_assign.pop(cell, None)
            self._derniere_cfp.pop(cell, None)
        for m in self.missions_actives.values():
            m["offres"] = [o for o in m["offres"] if o["agent"] != agent_id]

    def _annuler_mission(self, cell):
        mission = self.missions_actives.pop(cell, None)
        if mission:
            for o in mission["offres"]:
                self._envoyer("REJECT-PROPOSAL", o["agent"], {"cell": cell})

    # ================================================================
    #  Entretien
    # ================================================================
    def _purger(self):
        for cell in [c for c, t in self.zones_terminees.items()
                     if self.tick - t >= DELAI_ZONE_TERMINEE]:
            del self.zones_terminees[cell]
        for cell in [c for c, e in self._quarantaine.items() if self.tick >= e]:
            del self._quarantaine[cell]
        for k in [k for k, e in self._blacklist.items() if self.tick >= e]:
            del self._blacklist[k]
        for cell in [c for c, t in self._tick_assign.items()
                     if self.tick - t >= DELAI_MAX_MISSION]:
            self.agents_assignes.pop(cell, None)
            del self._tick_assign[cell]

    # ================================================================
    #  Lancement des CFP (limité à la capacité de la flotte)
    # ================================================================
    def _zone_eligible(self, cell, info):
        seuil = SCORE_MIN_ALERTE.get(info["type"], SCORE_MIN_DEFAUT)
        return (info["score"] >= seuil
                and cell not in self.agents_assignes
                and cell not in self.zones_terminees
                and cell not in self.missions_actives
                and cell not in self._quarantaine
                and self.tick - self._derniere_cfp.get(cell, -10 ** 6)
                    >= PERIODE_RELANCE)

    def _slots_cfp(self):
        if not self.camions_connus:
            return SLOTS_INITIAUX
        occupes = len(set(self.agents_assignes.values()))
        return max(0, len(self.camions_connus) - occupes
                   - len(self.missions_actives) + 1)

    def _lancer_cfp(self):
        slots = self._slots_cfp()
        if slots <= 0:
            return
        ordre = sorted(self.priorites.items(),
                       key=lambda kv: (-kv[1]["score"], kv[0]))
        for cell, info in ordre:
            if slots <= 0:
                break
            if not self._zone_eligible(cell, info):
                continue
            self.missions_actives[cell] = {"tick_debut": self.tick, "offres": []}
            self._derniere_cfp[cell] = self.tick
            self.nb_cfp[cell] += 1
            self._envoyer("CFP", "broadcast",
                          {"cell": cell, "score": info["score"]})
            slots -= 1

    # ================================================================
    #  Attribution (coût le plus bas gagne)
    # ================================================================
    def _attribuer_missions(self):
        occupes = set(self.agents_assignes.values())
        echues = [(c, m) for c, m in self.missions_actives.items()
                  if self.tick - m["tick_debut"] >= DELAI_COLLECTE_OFFRES]
        echues.sort(key=lambda cm: (-self.priorites.get(cm[0], {}).get("score", 0),
                                    cm[1]["tick_debut"], cm[0]))
        for cell, mission in echues:
            valides = [o for o in mission["offres"]
                       if o["agent"] not in occupes
                       and (cell, o["agent"]) not in self._blacklist]
            gagnant = (min(valides, key=lambda o: (o["cout"], -o["eau"],
                                                   o["agent"]))["agent"]
                       if valides else None)
            for o in mission["offres"]:
                perf = "ACCEPT-PROPOSAL" if o["agent"] == gagnant else "REJECT-PROPOSAL"
                self._envoyer(perf, o["agent"], {"cell": cell})
            del self.missions_actives[cell]
            if gagnant is not None:
                self.agents_assignes[cell] = gagnant
                self._tick_assign[cell] = self.tick
                occupes.add(gagnant)

    # ================================================================
    def _envoyer(self, performative, receiver, content):
        self.messages_sortants.append({
            "performative": performative, "sender": self.id,
            "receiver": receiver, "content": content,
            "timestamp": self.tick,
        })

    def get_log_info(self):
        return (f"  -> {self.id} | priorités:{len(self.priorites):2d} "
                f"| CFP en cours:{len(self.missions_actives):2d} "
                f"| assignées:{dict(self.agents_assignes)} "
                f"| éteintes:{len(self.zones_terminees):2d} "
                f"| quarantaine:{len(self._quarantaine)}")