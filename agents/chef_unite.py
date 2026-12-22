"""Chef d'unité : Contract Net par FOYER. Ne dépend d'aucun effectif (E5-bis) :
appel d'offres selon le besoin des foyers, offres libres, réaffectation si
un foyer critique reste sans offre. Accepte aussi les missions spontanées."""
from collections import defaultdict, deque

import config as C

P = C.CHEF
# Constantes exposées pour les tests (valeurs par défaut de config.CHEF)
DELAI_COLLECTE_OFFRES = P["DELAI_COLLECTE_OFFRES"]
MAX_ABANDONS_ZONE = P["MAX_ABANDONS_FOYER"]
PERIODE_RELANCE = P["PERIODE_RELANCE"]

class ChefUnite:
    def __init__(self, chef_id="Chef_1", bus=None, evaluateur_id="Evaluateur_1", cerveau=None):
        self.id = chef_id
        self.bus = bus
        self.evaluateur_id = evaluateur_id
        self.cerveau = cerveau         # rl/agent_chef.PolitiqueChef ; None = règles d'origine
        if self.bus is not None:
            self.bus.enregistrer_agent(self.id, ())
        self.tick = 0

        self.priorites = {}            # fid -> info foyer
        self.missions_actives = {}     # fid -> {tick_debut, offres, n}
        self.agents_assignes = {}      # fid -> set(camions)
        self.messages_sortants = []

        self._derniere_cfp = {}
        self._tick_assign = {}
        self._abandons = defaultdict(int)
        self._blacklist = {}
        self._quarantaine = {}
        self._derniere_reaff = {}
        self._sans_offre = {}          # fid -> tick d'un CFP resté sans gagnant
        self.nb_cfp = defaultdict(int)
        self.nb_abandons = 0
        self.journal = deque(maxlen=300)

    def _log(self, txt):
        self.journal.append(f"t{self.tick}: {txt}")

    def etape(self):
        self.tick += 1
        self._lire_messages()
        self._purger()
        if self.tick % P["PERIODE_PING"] == 0:
            self._envoyer("INFORM", "broadcast", {"type": "chef_ping"})
        if self.tick % P["PERIODE_REEVAL"] == 0:
            self._reaffecter()
        self._lancer_cfp()
        self._attribuer_missions()
        if self.tick % P["PERIODE_FOYER_MAJ"] == 0:
            self._diffuser_foyers()
        msgs, self.messages_sortants = self.messages_sortants, []
        return msgs

    # ---------------- Réception ----------------
    def _lire_messages(self):
        if self.bus is None:
            return
        for msg in self.bus.recevoir(self.id):
            perf = msg.get("performative")
            content = msg.get("content", {}) or {}
            sender = msg.get("sender")
            if perf == "INFORM":
                t = content.get("type")
                if t == "priorites":
                    self._maj_priorites(content.get("foyers", ()))
                elif t == "feu_eteint" and self.evaluateur_id:
                    self._envoyer("INFORM", self.evaluateur_id, {
                        "type": "feu_eteint",
                        "cells": content.get("cells") or [content.get("cell", ())]})
                elif t == "libre":
                    self._liberer(content.get("foyer"), sender)
                elif t == "mission_spontanee":      # un camion s'est engagé seul
                    fid = content.get("foyer")
                    self.agents_assignes.setdefault(fid, set()).add(sender)
                    self._tick_assign[(fid, sender)] = self.tick
                    self._log(f"{sender} volontaire sur {fid}")
                elif t == "feu_signale":
                    self._log(f"{sender} autonome signale {content.get('cell')}")
            elif perf == "PROPOSE":
                self._recevoir_offre(sender, content)
            elif perf == "REFUSE":
                self._recevoir_refus(sender, content)

    def _maj_priorites(self, foyers):
        nouvelles = {f["id"]: f for f in foyers}
        for fid in list(self.priorites):
            if fid not in nouvelles:
                self._annuler_mission(fid)
                self._log(f"foyer {fid} disparu")
        self.priorites = nouvelles

    def _recevoir_offre(self, sender, content):
        fid = content.get("foyer")
        m = self.missions_actives.get(fid)
        if m is None:
            self._envoyer("REJECT-PROPOSAL", sender, {"foyer": fid})
            return
        if any(o["agent"] == sender for o in m["offres"]):
            return
        d = content.get("distance", 10 ** 6)
        m["offres"].append({"agent": sender, "distance": d,
                            "cout": content.get("cout", d),
                            "eau": content.get("eau", 0.0),
                            "position": content.get("position")})

    def _recevoir_refus(self, sender, content):
        fid = content.get("foyer")
        if sender not in self.agents_assignes.get(fid, ()):
            return
        self._liberer(fid, sender)
        self.nb_abandons += 1
        if content.get("raison") == "Inatteignable":
            self._blacklist[(fid, sender)] = self.tick + P["DELAI_BLACKLIST"]
            self._abandons[fid] += 1
            if self._abandons[fid] >= P["MAX_ABANDONS_FOYER"]:
                self._quarantaine[fid] = self.tick + P["DELAI_QUARANTAINE"]
                self._abandons[fid] = 0
                self._log(f"foyer {fid} en quarantaine (inatteignable)")

    def _liberer(self, fid, agent):
        s = self.agents_assignes.get(fid)
        if s is not None:
            s.discard(agent)
            if not s:
                del self.agents_assignes[fid]
        self._tick_assign.pop((fid, agent), None)

    def agent_retire(self, agent_id):
        for fid in list(self.agents_assignes):
            self._liberer(fid, agent_id)
        for m in self.missions_actives.values():
            m["offres"] = [o for o in m["offres"] if o["agent"] != agent_id]

    def _annuler_mission(self, fid):
        m = self.missions_actives.pop(fid, None)
        if m:
            for o in m["offres"]:
                self._envoyer("REJECT-PROPOSAL", o["agent"], {"foyer": fid})

    # ---------------- Entretien ----------------
    def _occupes(self):
        return set().union(*self.agents_assignes.values()) if self.agents_assignes else set()

    def _purger(self):
        for c in [c for c, e in self._quarantaine.items() if self.tick >= e]:
            del self._quarantaine[c]
        for k in [k for k, e in self._blacklist.items() if self.tick >= e]:
            del self._blacklist[k]
        for (fid, a) in [k for k, t in self._tick_assign.items()
                         if self.tick - t >= P["DELAI_MAX_MISSION"]]:
            self._liberer(fid, a)
        for f in [f for f, t in self._sans_offre.items() if self.tick - t > 4 * P["PERIODE_REEVAL"]]:
            del self._sans_offre[f]

    # ---------------- CFP : selon le besoin, jamais selon l'effectif ----------------
    def _eligible(self, fid, info):
        seuil = P["SCORE_MIN_ALERTE"].get(info["type"], P["SCORE_MIN_DEFAUT"])
        return (info["score"] >= seuil and fid not in self.missions_actives
                and fid not in self._quarantaine
                and self.tick - self._derniere_cfp.get(fid, -10 ** 6) >= P["PERIODE_RELANCE"])

    def _peut_cfp(self, fid):
        """Contraintes de protocole (pas de décision) : pas de mission en cours, pas en quarantaine,
        délai de relance écoulé."""
        return (fid not in self.missions_actives and fid not in self._quarantaine
                and self.tick - self._derniere_cfp.get(fid, -10 ** 6) >= P["PERIODE_RELANCE"])

    def _lancer_cfp(self):
        ordre = sorted(self.priorites.items(), key=lambda kv: (-kv[1]["score"], kv[0]))
        demandes = None
        if self.cerveau is not None and self.cerveau.cfp_pret():
            # le modèle décide, pour chaque foyer candidat : lancer ou non, et combien de camions
            demandes = self.cerveau.decider_cfp(
                self, [(f, i) for f, i in ordre if self._peut_cfp(f)])
        for fid, info in ordre:
            if demandes is None:
                if not self._eligible(fid, info):
                    continue
                manque = info["besoin"] - len(self.agents_assignes.get(fid, ()))
            else:
                manque = demandes.get(fid, 0)
            if manque <= 0:
                continue
            self.missions_actives[fid] = {"tick_debut": self.tick, "offres": [], "n": manque}
            self._derniere_cfp[fid] = self.tick
            self.nb_cfp[fid] += 1
            self._envoyer("CFP", "broadcast", {
                "foyer": fid, "centre": info["centre"], "bord": info["bord"][:40],
                "score": info["score"], "n": manque})

    def _contenu_foyer(self, fid):
        i = self.priorites[fid]
        return {"foyer": fid, "centre": i["centre"], "cases": i["cases"], "bord": i["bord"]}

    # ---------------- Attribution ----------------
    def _attribuer_missions(self):
        occupes = self._occupes()
        echues = [(f, m) for f, m in self.missions_actives.items()
                  if self.tick - m["tick_debut"] >= P["DELAI_COLLECTE_OFFRES"]]
        echues.sort(key=lambda fm: (-self.priorites.get(fm[0], {}).get("score", 0), fm[0]))
        for fid, m in echues:
            valides = sorted(
                (o for o in m["offres"] if o["agent"] not in occupes
                 and (fid, o["agent"]) not in self._blacklist),
                key=lambda o: (o["cout"], -o["eau"], o["agent"]))
            if self.cerveau is not None and len(valides) > m["n"]:
                gagnants = set(self.cerveau.choisir(self, fid, m, valides))   # le modèle choisit
            else:
                gagnants = {o["agent"] for o in valides[:m["n"]]}
            for o in m["offres"]:
                if o["agent"] in gagnants and fid in self.priorites:
                    self._envoyer("ACCEPT-PROPOSAL", o["agent"], self._contenu_foyer(fid))
                else:
                    gagnants.discard(o["agent"])
                    self._envoyer("REJECT-PROPOSAL", o["agent"], {"foyer": fid})
            del self.missions_actives[fid]
            if not gagnants:
                self._sans_offre[fid] = self.tick
            for a in gagnants:
                self.agents_assignes.setdefault(fid, set()).add(a)
                self._tick_assign[(fid, a)] = self.tick
                occupes.add(a)
            self._log(f"CFP {fid}: gagnants={sorted(gagnants)} offres="
                      f"{[(o['agent'], round(o['cout'], 1)) for o in m['offres']]}")

    def _diffuser_foyers(self):
        for fid, agents in self.agents_assignes.items():
            if fid in self.priorites:
                c = self._contenu_foyer(fid)
                c["type"] = "foyer_maj"
                for a in agents:
                    self._envoyer("INFORM", a, c)

    def _reaffecter(self):
        """Foyer critique sans aucun camion et sans offre : on déplace un camion
        d'un foyer nettement moins prioritaire (aucune connaissance de l'effectif)."""
        crit = [(f, i) for f, i in self.priorites.items()
                if i["score"] >= P["SEUIL_CRITIQUE"] and not self.agents_assignes.get(f)
                and f in self._sans_offre]
        if not crit:
            return
        fid, info = max(crit, key=lambda fi: fi[1]["score"])
        donneurs = [(f, s) for f, s in self.agents_assignes.items()
                    if f != fid and f in self.priorites
                    and self.priorites[f]["score"] <= info["score"] * P["RATIO_REAFFECTATION"]]
        for f0, s0 in sorted(donneurs, key=lambda fs: self.priorites[fs[0]]["score"]):
            cands = sorted(c for c in s0 if self.tick - self._derniere_reaff.get(c, -999)
                           >= P["COOLDOWN_REAFF"])
            if not cands:
                continue
            c = cands[0]
            self._liberer(f0, c)
            self.agents_assignes.setdefault(fid, set()).add(c)
            self._tick_assign[(fid, c)] = self.tick
            self._derniere_reaff[c] = self.tick
            msg = self._contenu_foyer(fid)
            msg["type"] = "reaffectation"
            self._envoyer("INFORM", c, msg)
            self._sans_offre.pop(fid, None)
            self._log(f"réaffectation {c}: {f0} -> {fid} (score {info['score']:.0f})")
            return

    def _envoyer(self, performative, receiver, content):
        self.messages_sortants.append({
            "performative": performative, "sender": self.id, "receiver": receiver,
            "content": content, "timestamp": self.tick})

    def get_log_info(self):
        return (f"  -> {self.id} | foyers:{len(self.priorites):2d} "
                f"| CFP:{len(self.missions_actives):2d} "
                f"| assignés:{ {k: sorted(v) for k, v in self.agents_assignes.items()} } "
                f"| quarantaine:{len(self._quarantaine)}")