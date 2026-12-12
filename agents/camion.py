from agents.navigation import MemoireLocale, prochain_pas, cheb


# ---------- Paramètres ----------
CAPACITE_MAX          = 100.0
CONSO_EAU             = 10.0
DEGATS_ARROSAGE       = 20.0
SEUIL_EAU_PROPOSITION = 20.0
DISTANCE_MAX_MISSION  = 25
SEUIL_EAU_REPRISE     = 50.0    # après ravitaillement en route : on reprend
SEUIL_EAU_REPLI       = 50.0    # au repos sous ce niveau : on retourne se remplir
SEUIL_REPRISE_MISSION = 60.0    # à la base, avec une mission en attente : on repart dès ce niveau

PORTEE_APPROCHE   = 1
PORTEE_ARROSAGE   = 2
RAYON_PERCEPTION  = 2
PATIENCE_BLOCAGE  = 12

PERIODE_REQUEST_EAU = 5
DELAI_ATTENTE_EAU   = 15
TAUX_RECHARGE_BASE  = 4.0       # point d'eau de la base : débit LIMITÉ (le ravitailleur reste utile)
DELAI_CASE_TRAITEE  = 5
POIDS_EAU_OFFRE     = 0.5       # surcoût d'offre par tranche de CONSO_EAU manquante


class Camion:
    """Agent à buts : répond aux appels d'offres (offre calculée localement),
    rejoint le feu par A* sur sa carte mémorisée, arrose, gère son eau."""

    def __init__(self, camion_id, x, y, taille, base_position, bus=None):
        self.id            = camion_id
        self.taille        = taille
        self.x, self.y     = x, y
        self.base_position = base_position
        self.bus           = bus
        if self.bus is not None:
            self.bus.enregistrer_agent(self.id)

        self.tick        = 0
        self.etat        = "DISPONIBLE"
        self.eau         = CAPACITE_MAX
        self.capacite_max = CAPACITE_MAX

        self.cible   = None
        self.chef_id = None
        self.propositions = {}
        self.portee_effective = PORTEE_APPROCHE
        self.derniere_case_eteinte = None
        self.tick_derniere_eteinte = -999

        # Navigation
        self.memoire = MemoireLocale()
        self.meilleure_distance = None
        self.sans_progres = 0

        self.tick_demande_eau = None

        self.terrain_local = {}
        self.feux_locaux   = {}

        self.messages_sortants = []

    # ================================================================
    #  1. Perception
    # ================================================================
    def _percevoir(self, env):
        p = env.percevoir(self.x, self.y, RAYON_PERCEPTION)
        self.terrain_local = p["terrain"]
        self.feux_locaux   = p["feux"]
        self.memoire.maj(p, self.tick)

    def _sur_base(self):
        return self.terrain_local.get((self.x, self.y)) == 4

    # ================================================================
    #  2. Messages
    # ================================================================
    def _envoyer(self, performative, receiver, content):
        self.messages_sortants.append({
            "performative": performative, "sender": self.id,
            "receiver": receiver, "content": content,
            "timestamp": self.tick,
        })

    def _lire_messages(self):
        if self.bus is None:
            return
        for msg in self.bus.recevoir(self.id):
            self._traiter_message(msg)

    def _traiter_message(self, msg):
        perf    = msg.get("performative")
        content = msg.get("content", {}) or {}
        sender  = msg.get("sender")

        if perf == "CFP":
            self._repondre_cfp(sender, tuple(content.get("cell", ())))
        elif perf == "ACCEPT-PROPOSAL":
            self._accepter_mission(sender, tuple(content.get("cell", ())))
        elif perf == "REJECT-PROPOSAL":
            self.propositions.pop(tuple(content.get("cell", ())), None)
        elif perf == "INFORM" and content.get("type") == "ravitaillement":
            self._recevoir_eau(float(content.get("quantite", 0.0)))

    def _repondre_cfp(self, chef, cell):
        if len(cell) != 2 or not (0 <= cell[0] < self.taille
                                  and 0 <= cell[1] < self.taille):
            return
        dist = cheb((self.x, self.y), cell)

        if self.etat != "DISPONIBLE":
            raison = "Occupé"
        elif self.eau <= SEUIL_EAU_PROPOSITION:
            raison = "Pas d'eau"
        elif dist >= DISTANCE_MAX_MISSION:
            raison = "Trop loin"
        elif (cell == self.derniere_case_eteinte
              and self.tick - self.tick_derniere_eteinte < DELAI_CASE_TRAITEE):
            raison = "Déjà traitée"
        else:
            raison = None

        if raison is not None:
            self._envoyer("REFUSE", chef, {"cell": cell, "raison": raison})
            return

        # Décision locale : l'offre intègre la distance ET l'état du réservoir
        cout = dist + POIDS_EAU_OFFRE * (self.capacite_max - self.eau) / CONSO_EAU
        self.propositions[cell] = chef
        self._envoyer("PROPOSE", chef, {
            "cell": cell, "position": (self.x, self.y),
            "distance": dist, "cout": cout, "eau": self.eau})

    def _accepter_mission(self, chef, cell):
        if len(cell) != 2:
            candidates = [c for c, ch in self.propositions.items() if ch == chef]
            if len(candidates) != 1:
                return
            cell = candidates[0]
        if self.etat != "DISPONIBLE" or self.eau <= 0:
            self._envoyer("REFUSE", chef, {"cell": cell, "raison": "Occupé"})
            return
        self.cible   = cell
        self.chef_id = chef
        self.propositions.clear()
        self._demarrer_navigation(cell)
        self.etat = "EN_ROUTE"

    def _recevoir_eau(self, quantite):
        self.eau = min(self.capacite_max, self.eau + quantite)
        if self.etat == "DEMANDE_EAU" and self.eau > SEUIL_EAU_REPRISE:
            self.tick_demande_eau = None
            self.etat = "INTERVENTION" if self.cible is not None else "DISPONIBLE"

    # ================================================================
    #  3. Navigation (A* sur la carte mémorisée)
    # ================================================================
    def _demarrer_navigation(self, cible):
        self.portee_effective   = PORTEE_APPROCHE
        self.meilleure_distance = cheb((self.x, self.y), cible)
        self.sans_progres       = 0

    def _avancer_vers(self, target, portee=0):
        """Un pas vers target (arrêt à distance <= portee). False si bloqué."""
        bloquees = self.memoire.bloquees(self.tick)
        pas = prochain_pas((self.x, self.y), target, self.taille, bloquees, portee)
        if pas is None:
            return False
        self.x, self.y = pas
        return True

    # ================================================================
    #  4. Machine à états
    # ================================================================
    def etape(self, env):
        self.tick += 1
        self._lire_messages()
        self._percevoir(env)

        if self.cible is None and self.etat in ("EN_ROUTE", "INTERVENTION"):
            self.etat = "DISPONIBLE"

        if   self.etat == "DISPONIBLE":   self._etat_disponible()
        elif self.etat == "EN_ROUTE":     self._etat_en_route()
        elif self.etat == "INTERVENTION": self._etat_intervention(env)
        elif self.etat == "DEMANDE_EAU":  self._etat_demande_eau()
        elif self.etat == "RECHARGE":     self._etat_recharge()

        msgs = self.messages_sortants
        self.messages_sortants = []
        return msgs

    def _etat_disponible(self):
        if self._sur_base():
            if self.eau < self.capacite_max:
                self.eau = min(self.capacite_max, self.eau + TAUX_RECHARGE_BASE)
        elif self.eau < SEUIL_EAU_REPLI:
            self.etat = "RECHARGE"       # au repos et à moitié vide : on se remplit

    def _etat_en_route(self):
        pos  = (self.x, self.y)
        dist = cheb(pos, self.cible)

        if dist <= RAYON_PERCEPTION and self.cible not in self.feux_locaux:
            self._terminer_mission()
            return

        if dist <= self.portee_effective:
            self.etat = "INTERVENTION"
            return

        if dist < self.meilleure_distance:
            self.meilleure_distance = dist
            self.sans_progres = 0
        else:
            self.sans_progres += 1
        if self.sans_progres >= PATIENCE_BLOCAGE:
            self._abandonner("Inatteignable")
            return

        if not self._avancer_vers(self.cible, self.portee_effective):
            # Cible encerclée : impossible de se rapprocher mais le jet porte
            if dist <= PORTEE_ARROSAGE:
                self.portee_effective = PORTEE_ARROSAGE
                self.etat = "INTERVENTION"

    def _etat_intervention(self, env):
        if cheb((self.x, self.y), self.cible) > self.portee_effective:
            self.etat = "EN_ROUTE"
            return
        if self.cible not in self.feux_locaux:
            self._terminer_mission()
            return
        if self.eau <= 0:
            self._entrer_demande_eau()
            return

        conso = min(CONSO_EAU, self.eau)
        reste = env.eteindre(self.cible[0], self.cible[1],
                             DEGATS_ARROSAGE * conso / CONSO_EAU)
        self.eau = max(0.0, self.eau - conso)

        if reste <= 0:
            self._terminer_mission()
        elif self.eau <= 0:
            self._entrer_demande_eau()

    def _etat_demande_eau(self):
        attente = self.tick - self.tick_demande_eau
        if attente >= DELAI_ATTENTE_EAU:
            self.etat = "RECHARGE"
            return
        if attente > 0 and attente % PERIODE_REQUEST_EAU == 0:
            self._demander_eau()

    def _etat_recharge(self):
        if self._sur_base():
            self.eau = min(self.capacite_max, self.eau + TAUX_RECHARGE_BASE)
            pret = self.eau >= self.capacite_max or \
                   (self.cible is not None and self.eau >= SEUIL_REPRISE_MISSION)
            if pret:
                if self.cible is not None:
                    self._demarrer_navigation(self.cible)
                    self.etat = "EN_ROUTE"
                else:
                    self.etat = "DISPONIBLE"
        else:
            self._avancer_vers(self.base_position)

    # ================================================================
    #  5. Fin / abandon de mission, demande d'eau
    # ================================================================
    def _terminer_mission(self):
        if self.cible is not None:
            self.derniere_case_eteinte = self.cible
            self.tick_derniere_eteinte = self.tick
            if self.chef_id is not None:
                self._envoyer("INFORM", self.chef_id,
                              {"type": "feu_eteint", "cell": self.cible})
        self.cible = None
        self.etat  = "DISPONIBLE"

    def _abandonner(self, raison):
        if self.chef_id is not None:
            self._envoyer("REFUSE", self.chef_id,
                          {"cell": self.cible, "raison": raison})
        self.cible = None
        self.etat  = "DISPONIBLE"

    def _entrer_demande_eau(self):
        self.etat = "DEMANDE_EAU"
        self.tick_demande_eau = self.tick
        self._demander_eau()

    def _demander_eau(self):
        # Pas de clé "cell" : les drones, qui reçoivent aussi ce broadcast,
        # ne le prennent pas pour une relève. Le besoin est précisé pour que
        # le ravitailleur ne livre que ce qui rentre dans le réservoir.
        self._envoyer("REQUEST", "broadcast",
                      {"type": "eau", "position": (self.x, self.y),
                       "eau": self.eau, "capacite": self.capacite_max})

    # ================================================================
    #  6. Log
    # ================================================================
    def get_log_info(self):
        cible = f"{self.cible}" if self.cible is not None else "None"
        return (f"  -> {self.id} | Pos:({self.x:2d},{self.y:2d}) "
                f"| {self.etat:12s} | Eau:{self.eau:5.1f} "
                f"| Cible:{cible:>10s}")