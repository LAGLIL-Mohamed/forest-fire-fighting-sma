"""Ravitailleur : anticipe (R1), claims de camion entre ravitailleurs (R2),
position d'attente sûre (R3, R7), position réactualisée (R4), transfert étalé (R6).

Trois décisions peuvent être apprises (rl/agent_rav.py), le reste reste en règles :
  - quoi faire en attente : « rien » / « servir » / « lac »   (`_etat_en_attente`)
  - quel camion de la file servir                             (`_prendre_prochain`)
  - combien remplir avant de quitter le lac                   (`_etat_remplissage`)
"""
import math

import config as C
from agents.navigation import MemoireLocale, prochain_pas, cheb

CAPACITE_MAX     = 300.0
TAUX_REMPLISSAGE = C.RAVITAILLEUR["TAUX_REMPLISSAGE"]
DEBIT_TRANSFERT  = C.RAVITAILLEUR["DEBIT_TRANSFERT"]
TRANSFERT_MAX    = 100.0
BESOIN_DEFAUT    = 100.0
SEUIL_EAU_COURSE = 40.0      # eau minimale pour aller servir un camion
SEUIL_DEPART_LAC = 240.0     # la règle de secours ne quitte le lac qu'à 80 %
EAU_URGENCE      = 10.0      # camion presque à sec : on part même avant d'être plein
PORTEE_TRANSFERT = 1
RAYON_PERCEPTION = 2
PATIENCE_BLOCAGE = 12
PORTEE_LAC_INIT  = 3
DELAI_PEREMPTION_REQUETE = 12
DELAI_IGNORE_SERVI = 6
DELAI_EVITE_BLOQUE = 20
POIDS_ATTENTE    = 0.2
NIVEAU_ANTICIPATION = 35.0
DUREE_CLAIM      = 20
DIST_ATTENTE_MIN, DIST_ATTENTE_MAX = 5, 12
ZONE_SECURITE    = 3

ABONNEMENTS = {"REQUEST:eau", "INFORM:niveau_eau", "CLAIM:rav_claim"}


class Ravitailleur:
    def __init__(self, rav_id, x, y, taille, position_lac, bus=None):
        self.id = rav_id
        self.taille = taille
        self.x, self.y = x, y
        self.position_lac = position_lac
        self.bus = bus
        if self.bus is not None:
            self.bus.enregistrer_agent(self.id, ABONNEMENTS)

        self.tick = 0
        self.agent_rl = None           # None = règles. Sinon politique apprise (rl/agent_rav.py)
        self.etat = "EN_ATTENTE"
        self.reservoir_eau = CAPACITE_MAX
        self.capacite_max = CAPACITE_MAX

        self.cible_camion = None
        self.file_attente = []
        self.camions_actifs = {}       # id -> {pos, foyer, tick, eau}
        self.claims_camions = {}       # camion -> (émetteur, expire, clé)
        self._servis = {}
        self._evites = {}

        self.memoire = MemoireLocale()
        self.meilleure_distance = None
        self.sans_progres = 0
        self.portee_lac = PORTEE_LAC_INIT
        self.terrain_local, self.feux_locaux = {}, {}
        self.messages_sortants = []
        self.nb_livraisons = 0
        self.eau_livree = 0.0
        self.departs_lac = []          # eau du réservoir à chaque départ du lac (contrôle)

    # ---------------- Perception ----------------
    def _percevoir(self, env):
        p = env.percevoir(self.x, self.y, RAYON_PERCEPTION)
        self.terrain_local = p["terrain"]
        self.feux_locaux = p["feux"]
        self.memoire.maj(p, self.tick)

    def _eau_adjacente(self):
        return any(self.terrain_local.get((self.x + dx, self.y + dy)) == 3
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1))

    # ---------------- Messages ----------------
    def _envoyer(self, performative, receiver, content):
        self.messages_sortants.append({
            "performative": performative, "sender": self.id, "receiver": receiver,
            "content": content, "timestamp": self.tick})

    def _lire_messages(self):
        if self.bus is None:
            return
        for msg in self.bus.recevoir(self.id):
            perf = msg.get("performative")
            content = msg.get("content", {}) or {}
            sender, t = msg.get("sender"), content.get("type")
            if perf == "REQUEST" and t == "eau":
                self._recevoir_requete(sender, content)
            elif perf == "INFORM" and t == "niveau_eau":
                self._recevoir_niveau(sender, content)
            elif perf == "INFORM" and t == "eau_annulee":
                self._annuler_requete(sender)
            elif perf == "CLAIM" and t == "rav_claim":
                self._recevoir_claim(sender, content)

    def _recevoir_niveau(self, sender, content):
        pos = tuple(content.get("position", ()))
        if len(pos) != 2:
            return
        self.camions_actifs[sender] = {"pos": pos, "tick": self.tick,
                                       "foyer": tuple(content.get("foyer") or pos),
                                       "eau": float(content.get("eau", BESOIN_DEFAUT))}
        if content.get("eau", 100.0) <= NIVEAU_ANTICIPATION:       # R1 : on anticipe
            self._recevoir_requete(sender, {"position": pos, "eau": content["eau"],
                                            "capacite": content.get("capacite", 100.0),
                                            "etat": content.get("etat")})

    def _recevoir_requete(self, sender, content):
        pos = tuple(content.get("position", ()))
        if len(pos) != 2:
            return
        if self.tick - self._servis.get(sender, -10 ** 6) < DELAI_IGNORE_SERVI:
            return
        if self.tick < self._evites.get(sender, 0) or self._claim_adverse(sender, pos):
            return
        if "eau" in content and "capacite" in content:
            besoin = max(0.0, float(content["capacite"]) - float(content["eau"]))
        else:
            besoin = BESOIN_DEFAUT
        besoin = min(besoin, TRANSFERT_MAX)
        eau = float(content.get("eau", BESOIN_DEFAUT))
        etat = content.get("etat") or "DEMANDE_EAU"
        if self.cible_camion and self.cible_camion["id"] == sender:
            self.cible_camion.update(pos=pos, tick=self.tick, besoin=besoin, eau=eau,
                                     etat=etat)                                   # R4
            return
        for e in self.file_attente:
            if e["id"] == sender:
                e.update(pos=pos, tick=self.tick, besoin=besoin, eau=eau, etat=etat)
                return
        self.file_attente.append({"id": sender, "pos": pos, "tick": self.tick,
                                  "depuis": self.tick, "besoin": besoin, "eau": eau,
                                  "etat": etat})

    def _annuler_requete(self, camion):
        """Le camion renonce à l'attente (recharge directe) : on arrête de le servir."""
        self.file_attente = [e for e in self.file_attente if e["id"] != camion]
        if self.cible_camion is not None and self.cible_camion["id"] == camion:
            self._abandonner_cible()

    # ---------------- Claims entre ravitailleurs (R2) ----------------
    def _ma_cle(self, pos):
        return (cheb((self.x, self.y), pos), self.id)

    def _claim_adverse(self, camion, pos=None):
        r = self.claims_camions.get(camion)
        if r is None or r[1] <= self.tick or r[0] == self.id:
            return False
        return pos is None or tuple(r[2]) < self._ma_cle(pos)

    def _recevoir_claim(self, sender, content):
        camion = content.get("camion")
        self.claims_camions[camion] = (sender, content.get("expire", 0),
                                       tuple(content.get("cle", (10 ** 6, sender))))
        self.file_attente = [e for e in self.file_attente
                             if not (e["id"] == camion and self._claim_adverse(camion, e["pos"]))]

    def _envoyer_claim(self):
        c = self.cible_camion
        self._envoyer("CLAIM", "broadcast", {
            "type": "rav_claim", "camion": c["id"], "expire": self.tick + DUREE_CLAIM,
            "cle": self._ma_cle(c["pos"])})

    # ---------------- Navigation ----------------
    def _demarrer_navigation(self, cible):
        self.meilleure_distance = cheb((self.x, self.y), cible)
        self.sans_progres = 0

    def _bloque(self, dist):
        if dist < self.meilleure_distance:
            self.meilleure_distance, self.sans_progres = dist, 0
        else:
            self.sans_progres += 1
        return self.sans_progres >= PATIENCE_BLOCAGE

    def _avancer_vers(self, target, portee=0):
        pas = prochain_pas((self.x, self.y), target, self.taille,
                           self.memoire.bloquees(self.tick), portee,
                           penalisees=self.memoire.zone_securite(self.tick))   # R7
        if pas is None:
            return False
        self.x, self.y = pas
        return True

    # ---------------- Machine à états ----------------
    def etape(self, env):
        self.tick += 1
        self._lire_messages()
        self._purger()
        self._percevoir(env)
        if   self.etat == "EN_ATTENTE":     self._etat_en_attente()
        elif self.etat == "EN_ROUTE":       self._etat_en_route()
        elif self.etat == "RAVITAILLEMENT": self._etat_ravitaillement()
        elif self.etat == "RETOUR_LAC":     self._etat_retour_lac()
        elif self.etat == "REMPLISSAGE":    self._etat_remplissage()
        msgs, self.messages_sortants = self.messages_sortants, []
        return msgs

    def _purger(self):
        self.file_attente = [e for e in self.file_attente
                             if self.tick - e["tick"] <= DELAI_PEREMPTION_REQUETE]
        for k in [k for k, t in self._servis.items() if self.tick - t >= DELAI_IGNORE_SERVI]:
            del self._servis[k]
        for k in [k for k, t in self._evites.items() if self.tick >= t]:
            del self._evites[k]
        for k in [k for k, r in self.claims_camions.items() if r[1] <= self.tick]:
            del self.claims_camions[k]
        for k in [k for k, a in self.camions_actifs.items() if self.tick - a["tick"] > 40]:
            del self.camions_actifs[k]

    # ---------------- Aides de décision ----------------
    def _peut_servir(self):
        """Servir n'a de sens qu'avec assez d'eau pour le camion."""
        return bool(self.file_attente) and self.reservoir_eau >= SEUIL_EAU_COURSE

    def _camion_urgent(self):
        """Un camion de la file est presque à sec : ne pas attendre le plein."""
        return any(e.get("eau", BESOIN_DEFAUT) <= EAU_URGENCE for e in self.file_attente)

    def moyenne_depart_lac(self):
        """Eau moyenne au départ du lac (0 si aucun départ). Sert au contrôle."""
        return sum(self.departs_lac) / len(self.departs_lac) if self.departs_lac else 0.0

    # ---------------- EN_ATTENTE ----------------
    def _etat_en_attente(self):
        regles = self._choix_regles_attente()
        opts = ["rien"]
        if self._peut_servir():
            opts.append("servir")
        if self.reservoir_eau < self.capacite_max:
            opts.append("lac")
        if regles not in opts:                 # ne jamais proposer une option impossible
            regles = "lac" if "lac" in opts else "rien"
        agent = getattr(self, "agent_rl", None)
        if agent is None:
            choix = regles
        else:
            choix = opts[agent.choisir(self, opts, opts.index(regles))]
        if choix == "servir":
            self._prendre_prochain()
        elif choix == "lac":
            self._aller_au_lac()
        else:
            self._se_positionner()

    def _choix_regles_attente(self):
        """Règle d'origine : servir si l'eau suffit, sinon remplir, sinon se positionner."""
        if self._peut_servir():
            return "servir"
        if self.file_attente or self.reservoir_eau < self.capacite_max:
            return "lac"
        return "rien"

    def _se_positionner(self):
        """R3/R7 : entre le lac et le foyer actif, hors de portée du feu."""
        wp = self._position_attente()
        if wp is not None and (self.x, self.y) != wp:
            self._avancer_vers(wp)

    def _position_attente(self):
        """R3/R7 : entre le lac et le foyer actif, hors de portée du feu."""
        actifs = [a for a in self.camions_actifs.values()
                  if self.tick - a["tick"] <= 2 * DELAI_PEREMPTION_REQUETE]
        if not actifs:
            return None
        fx = sum(a["foyer"][0] for a in actifs) / len(actifs)
        fy = sum(a["foyer"][1] for a in actifs) / len(actifs)
        ux, uy = self.position_lac[0] - fx, self.position_lac[1] - fy
        n = math.hypot(ux, uy)
        if n == 0:
            return None
        ux, uy = ux / n, uy / n
        bloq = self.memoire.bloquees(self.tick)
        for d in range(DIST_ATTENTE_MIN, DIST_ATTENTE_MAX + 1):
            p = (int(round(fx + ux * d)), int(round(fy + uy * d)))
            if not (0 <= p[0] < self.taille and 0 <= p[1] < self.taille):
                continue
            if p in bloq or self.memoire.terrain.get(p) == 3:
                continue
            if any(cheb(p, f) <= ZONE_SECURITE for f in self.memoire.feux):
                continue
            return p
        return None

    # ---------------- Choix du camion ----------------
    def _prendre_prochain(self):
        pos = (self.x, self.y)
        cands = [k for k, e in enumerate(self.file_attente)
                 if not self._claim_adverse(e["id"], e["pos"])]
        if not cands:
            return

        def cout(j):
            e = self.file_attente[cands[j]]
            return (cheb(pos, e["pos"]) - POIDS_ATTENTE * (self.tick - e["depuis"]), j)

        # Règle d'origine : le camion le plus proche, moins un bonus d'attente.
        regles = min(range(len(cands)), key=cout)
        agent = getattr(self, "agent_rl", None)
        j = regles
        if agent is not None and hasattr(agent, "choisir_camion"):
            j = agent.choisir_camion(self, cands, regles)
        self.cible_camion = self.file_attente.pop(cands[j])
        self._demarrer_navigation(self.cible_camion["pos"])
        self._envoyer_claim()
        self.etat = "EN_ROUTE"

    def _aller_au_lac(self):
        self.portee_lac = PORTEE_LAC_INIT
        self._demarrer_navigation(self.position_lac)
        self.etat = "RETOUR_LAC"

    def _abandonner_cible(self):
        self.cible_camion = None
        self.etat = "EN_ATTENTE"

    # ---------------- EN_ROUTE ----------------
    def _etat_en_route(self):
        c = self.cible_camion
        if self.tick - c["tick"] > DELAI_PEREMPTION_REQUETE \
                or self._claim_adverse(c["id"], c["pos"]):
            self._abandonner_cible()
            return
        dist = cheb((self.x, self.y), c["pos"])
        if dist <= PORTEE_TRANSFERT:
            c["reste"] = c.get("besoin", BESOIN_DEFAUT)
            self.etat = "RAVITAILLEMENT"
            return
        if self._bloque(dist):
            self._evites[c["id"]] = self.tick + DELAI_EVITE_BLOQUE
            self._abandonner_cible()
            return
        if self.tick % 5 == 0:
            self._envoyer_claim()
        self._avancer_vers(c["pos"], PORTEE_TRANSFERT)

    # ---------------- RAVITAILLEMENT ----------------
    def _etat_ravitaillement(self):
        """R6 : transfert étalé sur plusieurs ticks (débit limité)."""
        c = self.cible_camion
        if (self.tick - c["tick"] > DELAI_PEREMPTION_REQUETE
                or cheb((self.x, self.y), c["pos"]) > PORTEE_TRANSFERT):
            self._abandonner_cible()
            return
        q = min(self.reservoir_eau, DEBIT_TRANSFERT, c.get("reste", BESOIN_DEFAUT))
        if q <= 0:
            self._abandonner_cible()
            return
        self._envoyer("INFORM", c["id"], {"type": "ravitaillement", "quantite": q})
        self.reservoir_eau -= q
        self.eau_livree += q
        c["reste"] = c.get("reste", BESOIN_DEFAUT) - q
        if c["reste"] <= 0.01 or self.reservoir_eau <= 0.01:
            self.nb_livraisons += 1
            self._servis[c["id"]] = self.tick
            self.file_attente = [e for e in self.file_attente if e["id"] != c["id"]]
            self.cible_camion = None
            self.etat = "EN_ATTENTE"

    # ---------------- RETOUR_LAC ----------------
    def _etat_retour_lac(self):
        if self._eau_adjacente():
            self.etat = "REMPLISSAGE"
            return
        if self._bloque(cheb((self.x, self.y), self.position_lac)):
            self.etat = "EN_ATTENTE"
            return
        if not self._avancer_vers(self.position_lac, self.portee_lac):
            self.portee_lac = max(1, self.portee_lac - 1)

    # ---------------- REMPLISSAGE ----------------
    def _regles_depart_lac(self):
        """Règle de secours : partir quand la file attend et que le réservoir est plein.

        Sans cette règle, le ravitailleur quittait le lac dès 50 d'eau, d'où un réservoir
        à 10-25 % et des allers-retours permanents.
        """
        if not self.file_attente:
            return False
        if self.reservoir_eau >= SEUIL_DEPART_LAC:
            return True
        return self._camion_urgent() and self._peut_servir()

    def _etat_remplissage(self):
        if not self._eau_adjacente():
            self.etat = "RETOUR_LAC"
            return
        self.reservoir_eau = min(self.capacite_max, self.reservoir_eau + TAUX_REMPLISSAGE)
        if self.reservoir_eau >= self.capacite_max:
            self.etat = "EN_ATTENTE"
            return
        agent = getattr(self, "agent_rl", None)
        if agent is None or not hasattr(agent, "choisir_depart_lac"):
            partir = self._regles_depart_lac()
        else:
            # Décision apprise : combien remplir avant de repartir vers les camions.
            opts = ["rester", "partir"]
            i_regles = 1 if self._regles_depart_lac() else 0
            partir = opts[agent.choisir_depart_lac(self, opts, i_regles)] == "partir"
            # Garde-fou : jamais quitter le lac sans de quoi servir un camion.
            if partir and self.reservoir_eau < SEUIL_EAU_COURSE:
                partir = False
        if partir and self.file_attente:
            self.departs_lac.append(self.reservoir_eau)
            self.etat = "EN_ATTENTE"

    def get_log_info(self):
        cible = self.cible_camion["id"] if self.cible_camion else "None"
        return (f"  -> {self.id} | Pos:({self.x:2d},{self.y:2d}) "
                f"| {self.etat:14s} | Eau:{self.reservoir_eau:5.1f} "
                f"| File:{len(self.file_attente)} | Cible:{cible} "
                f"| Départ lac moy:{self.moyenne_depart_lac():5.1f} "
                f"({len(self.departs_lac)})")