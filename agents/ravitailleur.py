from agents.navigation import MemoireLocale, prochain_pas, cheb


# ---------- Paramètres ----------
CAPACITE_MAX     = 300.0
TAUX_REMPLISSAGE = 50.0
TRANSFERT_MAX    = 100.0   # = capacité d'un camion (avant : 150, 50 d'eau perdue à chaque livraison)
BESOIN_DEFAUT    = 100.0   # si la demande ne précise pas le besoin
SEUIL_EAU_COURSE = 50.0    # un camion ne reprend qu'au-dessus de 50 : on ne livre pas moins

PORTEE_TRANSFERT = 1
RAYON_PERCEPTION = 2
PATIENCE_BLOCAGE = 12
PORTEE_LAC_INIT  = 3       # anneau autour du point "lac" ; réduit si pas d'eau adjacente
DELAI_PEREMPTION_REQUETE = 12
DELAI_IGNORE_SERVI  = 6
DELAI_EVITE_BLOQUE  = 20
POIDS_ATTENTE       = 0.2  # un camion qui attend depuis longtemps gagne en priorité


class Ravitailleur:
    """Logistique mobile : sert les demandes d'eau (coût = distance - ancienneté),
    ne livre que le besoin déclaré, navigue par A* sur sa carte mémorisée."""

    def __init__(self, rav_id, x, y, taille, position_lac, bus=None):
        self.id           = rav_id
        self.taille       = taille
        self.x, self.y    = x, y
        self.position_lac = position_lac
        self.bus          = bus
        if self.bus is not None:
            self.bus.enregistrer_agent(self.id)

        self.tick         = 0
        self.etat         = "EN_ATTENTE"
        self.reservoir_eau = CAPACITE_MAX
        self.capacite_max  = CAPACITE_MAX

        self.cible_camion = None     # {"id", "pos", "tick", "depuis", "besoin"}
        self.file_attente = []
        self._servis = {}
        self._evites = {}

        self.memoire = MemoireLocale()
        self.meilleure_distance = None
        self.sans_progres = 0
        self.portee_lac = PORTEE_LAC_INIT

        self.terrain_local = {}
        self.feux_locaux   = {}

        self.messages_sortants = []
        self.nb_livraisons = 0
        self.eau_livree    = 0.0

    # ================================================================
    #  Perception
    # ================================================================
    def _percevoir(self, env):
        p = env.percevoir(self.x, self.y, RAYON_PERCEPTION)
        self.terrain_local = p["terrain"]
        self.feux_locaux   = p["feux"]
        self.memoire.maj(p, self.tick)

    def _eau_adjacente(self):
        return any(self.terrain_local.get((self.x + dx, self.y + dy)) == 3
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1))

    # ================================================================
    #  Messages
    # ================================================================
    def _lire_messages(self):
        if self.bus is None:
            return
        for msg in self.bus.recevoir(self.id):
            content = msg.get("content", {}) or {}
            if msg.get("performative") == "REQUEST" and content.get("type") == "eau":
                self._recevoir_requete(msg.get("sender"), content)

    def _recevoir_requete(self, sender, content):
        pos = tuple(content.get("position", ()))
        if len(pos) != 2:
            return
        if self.tick - self._servis.get(sender, -10 ** 6) < DELAI_IGNORE_SERVI:
            return
        if self.tick < self._evites.get(sender, 0):
            return

        if "eau" in content and "capacite" in content:
            besoin = max(0.0, float(content["capacite"]) - float(content["eau"]))
        else:
            besoin = BESOIN_DEFAUT
        besoin = min(besoin, TRANSFERT_MAX)

        if self.cible_camion and self.cible_camion["id"] == sender:
            self.cible_camion.update(pos=pos, tick=self.tick, besoin=besoin)
            return
        for e in self.file_attente:
            if e["id"] == sender:
                e.update(pos=pos, tick=self.tick, besoin=besoin)
                return
        self.file_attente.append({"id": sender, "pos": pos, "tick": self.tick,
                                  "depuis": self.tick, "besoin": besoin})

    def _envoyer(self, performative, receiver, content):
        self.messages_sortants.append({
            "performative": performative, "sender": self.id,
            "receiver": receiver, "content": content,
            "timestamp": self.tick,
        })

    # ================================================================
    #  Navigation (A*)
    # ================================================================
    def _demarrer_navigation(self, cible):
        self.meilleure_distance = cheb((self.x, self.y), cible)
        self.sans_progres = 0

    def _bloque(self, dist):
        if dist < self.meilleure_distance:
            self.meilleure_distance = dist
            self.sans_progres = 0
        else:
            self.sans_progres += 1
        return self.sans_progres >= PATIENCE_BLOCAGE

    def _avancer_vers(self, target, portee=0):
        bloquees = self.memoire.bloquees(self.tick)
        pas = prochain_pas((self.x, self.y), target, self.taille, bloquees, portee)
        if pas is None:
            return False
        self.x, self.y = pas
        return True

    # ================================================================
    #  Machine à états
    # ================================================================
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
        for k in [k for k, t in self._servis.items()
                  if self.tick - t >= DELAI_IGNORE_SERVI]:
            del self._servis[k]
        for k in [k for k, t in self._evites.items() if self.tick >= t]:
            del self._evites[k]

    def _etat_en_attente(self):
        if self.file_attente:
            if self.reservoir_eau > SEUIL_EAU_COURSE:
                self._prendre_prochain()
            else:
                self._aller_au_lac()
        elif self.reservoir_eau < self.capacite_max:
            self._aller_au_lac()

    def _prendre_prochain(self):
        """Arbitrage local : proche d'abord, mais l'attente pèse dans le choix."""
        pos = (self.x, self.y)

        def cout(k):
            e = self.file_attente[k]
            return (cheb(pos, e["pos"]) - POIDS_ATTENTE * (self.tick - e["depuis"]), k)

        i = min(range(len(self.file_attente)), key=cout)
        self.cible_camion = self.file_attente.pop(i)
        self._demarrer_navigation(self.cible_camion["pos"])
        self.etat = "EN_ROUTE"

    def _aller_au_lac(self):
        self.portee_lac = PORTEE_LAC_INIT
        self._demarrer_navigation(self.position_lac)
        self.etat = "RETOUR_LAC"

    def _etat_en_route(self):
        c = self.cible_camion
        if self.tick - c["tick"] > DELAI_PEREMPTION_REQUETE:
            self._abandonner_cible()
            return
        dist = cheb((self.x, self.y), c["pos"])
        if dist <= PORTEE_TRANSFERT:
            self.etat = "RAVITAILLEMENT"
            return
        if self._bloque(dist):
            self._evites[c["id"]] = self.tick + DELAI_EVITE_BLOQUE
            self._abandonner_cible()
            return
        self._avancer_vers(c["pos"], PORTEE_TRANSFERT)

    def _abandonner_cible(self):
        self.cible_camion = None
        self.etat = "EN_ATTENTE"

    def _etat_ravitaillement(self):
        c = self.cible_camion
        if (self.tick - c["tick"] > DELAI_PEREMPTION_REQUETE
                or cheb((self.x, self.y), c["pos"]) > PORTEE_TRANSFERT):
            self._abandonner_cible()
            return
        # On ne livre que ce qui rentre dans le réservoir du camion : plus d'eau perdue
        quantite = min(self.reservoir_eau, TRANSFERT_MAX, c.get("besoin", BESOIN_DEFAUT))
        if quantite <= 0:
            self._abandonner_cible()
            return
        self._envoyer("INFORM", c["id"],
                      {"type": "ravitaillement", "quantite": quantite})
        self.reservoir_eau -= quantite
        self.nb_livraisons += 1
        self.eau_livree += quantite
        self._servis[c["id"]] = self.tick
        self.file_attente = [e for e in self.file_attente if e["id"] != c["id"]]
        self.cible_camion = None
        self.etat = "EN_ATTENTE"

    def _etat_retour_lac(self):
        if self._eau_adjacente():
            self.etat = "REMPLISSAGE"
            return
        if self._bloque(cheb((self.x, self.y), self.position_lac)):
            self.etat = "EN_ATTENTE"
            return
        if not self._avancer_vers(self.position_lac, self.portee_lac):
            # Dans l'anneau mais sans eau adjacente : on se rapproche encore
            self.portee_lac = max(1, self.portee_lac - 1)

    def _etat_remplissage(self):
        if not self._eau_adjacente():
            self.etat = "RETOUR_LAC"
            return
        self.reservoir_eau = min(self.capacite_max,
                                 self.reservoir_eau + TAUX_REMPLISSAGE)
        if self.reservoir_eau >= self.capacite_max:
            self.etat = "EN_ATTENTE"
        elif self.file_attente and self.reservoir_eau > SEUIL_EAU_COURSE:
            self.etat = "EN_ATTENTE"

    # ================================================================
    #  Log
    # ================================================================
    def get_log_info(self):
        cible = self.cible_camion["id"] if self.cible_camion else "None"
        return (f"  -> {self.id} | Pos:({self.x:2d},{self.y:2d}) "
                f"| {self.etat:14s} | Eau:{self.reservoir_eau:5.1f} "
                f"| File:{len(self.file_attente)} | Cible:{cible}")