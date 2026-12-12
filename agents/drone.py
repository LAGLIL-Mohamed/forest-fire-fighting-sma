import math
import numpy as np
from collections import deque


# ---------- Paramètres ----------
BATTERIE_MAX            = 100.0
BATTERIE_SEUIL_CRITIQUE = 15.0
CONSO_DEPLACEMENT       = 0.15
CONSO_BASE_PAR_TICK     = 0.01
TAUX_RECHARGE           = 4.0
MARGE_SECURITE          = 1.5
BATTERIE_REPRISE        = 95.0
BATTERIE_OPPORTUNISTE   = 70.0
BATTERIE_ECO            = 50.0
DUREE_CLAIM             = 15
PERIODE_REEVALUATION    = 3
DUREE_VISITES_PARTAGE   = 20
SEUIL_ARRIVEE           = 0.5
PERIODE_SCAN_FORCE      = 5

# --- Autonomie locale / émergence ---
AGE_MAX_FEU   = 25
RAYON_COM     = 10
AGE_PLAFOND   = 50
POIDS_AGE     = 1.0
POIDS_DIST    = 0.3
POIDS_REPULS  = 15.0
MEMOIRE_CIBLES   = 4
PENALITE_RECENTE = 50.0

# --- Exploration par points de passage (remplace le balayage ligne à ligne) ---
RAYON_VISION         = 3
AGE_PLAFOND_EXPLO    = 200   # une zone jamais vue vaut cet âge
POIDS_DIST_EXPLO     = 1.5
POIDS_REPULS_EXPLO   = 40.0  # répulsion vis-à-vis des points visés par les voisins
POIDS_QUADRANT       = 0.5   # rappel léger vers son quadrant d'origine
DUREE_CLAIM_EXPLO    = 25
SEUIL_ARRIVEE_EXPLO  = 1
AGE_ZONE_FRAICHE     = 5     # zone vue il y a < 5 ticks : inutile d'y aller
DELAI_RELAIS         = 6     # une cible reprise par relève est conservée ce temps-là


def _cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


class CarteMemoire:
    def __init__(self, taille):
        self.taille          = taille
        self.derniere_visite = np.full((taille, taille), -1, dtype=int)
        self.terrain_connu   = np.full((taille, taille), -1, dtype=int)
        self.feu_connu       = np.zeros((taille, taille), dtype=float)
        self.feu_date        = np.full((taille, taille), -1, dtype=int)


class Drone:
    """Agent autonome : éclaireur / traqueur, batterie, négociation locale."""

    RAYON = RAYON_VISION

    def __init__(self, drone_id, x, y, taille, quadrant_centre,
                 base_position, bus=None):
        self.id              = drone_id
        self.taille          = taille
        self.x, self.y       = x, y
        self.base_position   = base_position
        self.quadrant_centre = quadrant_centre
        self.bus             = bus
        if self.bus is not None:
            self.bus.enregistrer_agent(self.id)

        self.carte    = CarteMemoire(taille)
        self.tick     = 0
        self.batterie = BATTERIE_MAX

        self.derniere_case_scan = None
        self.dernier_scan_tick  = -999

        self.etat = "EXPLORATION"

        # Exploration : points de passage espacés de (2*RAYON+1) cases
        self.quadrant_atteint = True          # conservé pour compatibilité
        self.waypoints        = self._calculer_waypoints()
        self.cible_explo      = None
        self.explo_autres     = {}            # point visé par un voisin -> expiration

        # Couverture du front
        self.cible           = None
        self.cibles_recentes = deque(maxlen=MEMOIRE_CIBLES)
        self.claim_expire    = 0
        self.claims_autres   = {}
        self._claim_emetteur = {}             # case -> émetteur du claim
        self.front_connu     = {}

        # Relève (handover)
        self.request_envoyee_tick = None
        self.cible_relais         = None
        self.relais_expire        = 0

        self._disparues = []
        self.messages_sortants = []

    # ================================================================
    #  1. Perception et mémoire
    # ================================================================
    def percevoir(self, env):
        return env.percevoir(self.x, self.y, self.RAYON)

    def mettre_a_jour_carte(self, perception):
        """Met à jour la mémoire. Retourne les NOUVELLES cases de feu vues ;
        les feux qui ont disparu sont rangés dans self._disparues."""
        nouvelles = []
        self._disparues = []

        for c in perception["cases_vues"]:
            x, y = c
            self.carte.derniere_visite[y, x] = self.tick

        for c, t in perception["terrain"].items():
            x, y = c
            self.carte.terrain_connu[y, x] = t

        for c in perception["cases_vues"]:
            x, y = c
            if c not in perception["feux"]:
                if self.carte.feu_connu[y, x] > 0:
                    self._disparues.append(c)
                self.carte.feu_connu[y, x] = 0.0

        for c, i in perception["feux"].items():
            x, y = c
            if self.carte.feu_connu[y, x] == 0.0:
                nouvelles.append(c)
            self.carte.feu_connu[y, x] = i
            self.carte.feu_date[y, x] = self.tick

        return nouvelles

    def _sur_base(self):
        return self.carte.terrain_connu[self.y, self.x] == 4

    def _distance_base(self):
        bx, by = self.base_position
        return max(abs(bx - self.x), abs(by - self.y))

    def _seuil_retour(self):
        cout_par_coup = CONSO_DEPLACEMENT + CONSO_BASE_PAR_TICK
        return self._distance_base() * cout_par_coup * MARGE_SECURITE \
               + BATTERIE_SEUIL_CRITIQUE

    # ================================================================
    #  2. Front (BFS) + péremption de l'information
    # ================================================================
    def _purger_claims(self):
        for cell in list(self.claims_autres):
            if self.claims_autres[cell] <= self.tick:
                del self.claims_autres[cell]
                self._claim_emetteur.pop(cell, None)
        for cell in list(self.explo_autres):
            if self.explo_autres[cell] <= self.tick:
                del self.explo_autres[cell]

    def _recalculer_front(self):
        perime = (self.carte.feu_connu > 0) & \
                 (self.tick - self.carte.feu_date > AGE_MAX_FEU)
        self.carte.feu_connu[perime] = 0.0

        self._purger_claims()

        if not (self.carte.feu_connu > 0).any():
            self.front_connu = {}
            return

        feu_mask = self.carte.feu_connu > 0
        visited  = np.zeros_like(feu_mask, dtype=bool)
        all_fire = []
        for y, x in np.argwhere(feu_mask):
            if visited[y, x]:
                continue
            q = deque([(y, x)])
            visited[y, x] = True
            while q:
                cy, cx = q.popleft()
                all_fire.append((int(cx), int(cy)))
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < self.taille and 0 <= nx < self.taille:
                        if feu_mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))

        nouveau = {}
        for x, y in all_fire:
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < self.taille and 0 <= nx < self.taille:
                    if self.carte.terrain_connu[ny, nx] in (1, 2):
                        nouveau[(x, y)] = self.carte.feu_connu[y, x]
                        break

        self.front_connu = nouveau

    # ================================================================
    #  3. Messages entrants (portée limitée)
    # ================================================================
    def lire_messages(self):
        if self.bus is None:
            return
        for msg in self.bus.recevoir(self.id):
            self._traiter_message(msg)

    def _perd_conflit(self, cell, pos, sender):
        """Deux drones visent la même case : le plus proche la garde
        (égalité : id le plus petit)."""
        d_moi = math.hypot(cell[0] - self.x, cell[1] - self.y)
        d_autre = (math.hypot(cell[0] - pos[0], cell[1] - pos[1])
                   if pos is not None else float("inf"))
        return (d_autre, str(sender)) < (d_moi, self.id)

    def _traiter_message(self, msg):
        pos = msg.get("pos")
        if pos is not None and \
                math.hypot(pos[0] - self.x, pos[1] - self.y) > RAYON_COM:
            return

        perf    = msg.get("performative")
        content = msg.get("content", {}) or {}
        sender  = msg.get("sender")

        if perf == "INFORM":
            t = content.get("type")
            if t in ("front", "nouvelles_cases"):
                cases = content.get("front" if t == "front" else "cases", {})
                for cell, intensite in cases.items():
                    cx, cy = tuple(cell)
                    if not (0 <= cx < self.taille and 0 <= cy < self.taille):
                        continue
                    self.carte.feu_connu[cy, cx] = intensite
                    self.carte.feu_date[cy, cx]  = self.tick
            elif t == "feux_disparus":
                date = msg.get("timestamp", self.tick)
                for cell in content.get("cases", ()):
                    cx, cy = tuple(cell)
                    if 0 <= cx < self.taille and 0 <= cy < self.taille \
                            and self.carte.feu_date[cy, cx] <= date:
                        self.carte.feu_connu[cy, cx] = 0.0
            elif t == "visites_recentes":
                for cell, tick in content.get("visites", {}).items():
                    cx, cy = cell
                    if 0 <= cx < self.taille and 0 <= cy < self.taille:
                        if tick > self.carte.derniere_visite[cy, cx]:
                            self.carte.derniere_visite[cy, cx] = tick

        elif perf == "CLAIM":
            cell   = tuple(content.get("cell", ()))
            expire = content.get("expire", 0)
            if len(cell) != 2:
                return
            if content.get("mode") == "explo":
                self.explo_autres[cell] = max(self.explo_autres.get(cell, 0), expire)
                if self.cible_explo == cell and self._perd_conflit(cell, pos, sender):
                    self.cible_explo = None
                return
            self.claims_autres[cell] = max(self.claims_autres.get(cell, 0), expire)
            self._claim_emetteur[cell] = sender
            if self.cible == cell and self._perd_conflit(cell, pos, sender):
                self.cible = None

        elif perf == "REQUEST":
            cell = tuple(content.get("cell", ()))
            if len(cell) != 2:
                return
            # CORRECTIF : le claim de l'émetteur de la relève ne doit pas
            # bloquer la relève elle-même (il la libère en la demandant).
            if self._claim_emetteur.get(cell) == sender:
                self.claims_autres.pop(cell, None)
                self._claim_emetteur.pop(cell, None)

            dist = math.hypot(cell[0] - self.x, cell[1] - self.y)
            disponible = (self.etat == "EXPLORATION"
                          or (self.etat == "COUVERTURE" and self.cible is None))
            peut_accepter = (
                disponible
                and self.batterie > 50.0
                and dist < 20
                and cell not in self.claims_autres
            )
            if peut_accepter:
                self.etat  = "COUVERTURE"
                self.cible = cell
                # on fait confiance au témoignage de l'émetteur le temps d'arriver
                self.cible_relais  = cell
                self.relais_expire = self.tick + DELAI_RELAIS
                cx, cy = cell
                if 0 <= cx < self.taille and 0 <= cy < self.taille \
                        and self.carte.feu_connu[cy, cx] == 0.0:
                    self.carte.feu_connu[cy, cx] = float(content.get("intensite", 30.0)) or 30.0
                    self.carte.feu_date[cy, cx]  = self.tick
                self._envoyer_claim(cell)
                self.messages_sortants.append({
                    "performative": "ACCEPT", "sender": self.id,
                    "receiver": sender,
                    "content": {"cell": cell}, "timestamp": self.tick,
                })
            else:
                self.messages_sortants.append({
                    "performative": "REFUSE", "sender": self.id,
                    "receiver": sender,
                    "content": {"cell": cell}, "timestamp": self.tick,
                })

        elif perf in ("ACCEPT", "REFUSE"):
            if self.request_envoyee_tick is not None:
                self.request_envoyee_tick = None
                self.cible = None

    # ================================================================
    #  4. Machine à états
    # ================================================================
    def _decider_etat(self):
        if self.batterie <= 0.0:
            self.etat = "CRASH"
            return
        if self.etat == "CRASH":
            return

        on_base = self._sur_base()

        if on_base and (self.etat in ("RECHARGE", "IMMOBILE")
                        or self.batterie < BATTERIE_OPPORTUNISTE):
            if self.batterie >= BATTERIE_REPRISE:
                self.etat = "COUVERTURE" if self.front_connu else "EXPLORATION"
                self.request_envoyee_tick = None
                self.cible_explo = None
            else:
                self.etat = "IMMOBILE"
            return

        if not on_base and (self.etat == "RECHARGE"
                            or self.batterie < self._seuil_retour()):
            if (self.etat == "COUVERTURE"
                    and self.cible is not None
                    and self.request_envoyee_tick is None):
                self._envoyer_request(self.cible)
                self.request_envoyee_tick = self.tick
                self.cible = None
            self.etat = "RECHARGE"
            return

        self.etat = "COUVERTURE" if self.front_connu else "EXPLORATION"

    # ================================================================
    #  5. Choix de cible sur le front : âge + distance + répulsion
    # ================================================================
    def _choisir_cible(self):
        if not self.front_connu:
            return None

        claimed = set(self.claims_autres.keys())
        candidates = [c for c in self.front_connu
                      if c not in claimed and c != (self.x, self.y)]
        if not candidates:
            return None

        def score(c):
            d   = math.hypot(c[0] - self.x, c[1] - self.y)
            age = min(self.tick - self.carte.derniere_visite[c[1], c[0]], AGE_PLAFOND)
            repuls = sum(1.0 / (1.0 + math.hypot(c[0] - a[0], c[1] - a[1]))
                         for a in claimed)
            recente = PENALITE_RECENTE if c in self.cibles_recentes else 0.0
            return (POIDS_AGE * age - POIDS_DIST * d
                    - POIDS_REPULS * repuls - recente)

        cible = max(candidates, key=lambda c: (score(c), -c[0], -c[1]))
        self.cibles_recentes.append(cible)
        return cible

    # ================================================================
    #  6. Déplacement et exploration
    # ================================================================
    def _avancer_vers(self, target):
        if target is None or (self.x, self.y) == target:
            return
        dx = 0 if target[0] == self.x else (1 if target[0] > self.x else -1)
        dy = 0 if target[1] == self.y else (1 if target[1] > self.y else -1)
        nx = max(0, min(self.taille - 1, self.x + dx))
        ny = max(0, min(self.taille - 1, self.y + dy))
        if (nx, ny) != (self.x, self.y):
            self.x, self.y = nx, ny
            self.batterie = max(0.0, self.batterie - CONSO_DEPLACEMENT)

    def _calculer_waypoints(self):
        """Grille de points espacés de (2*RAYON+1) : un passage sur chacun
        couvre toute la carte sans recouvrement."""
        T, R = self.taille, self.RAYON
        pas = 2 * R + 1
        coords = list(range(min(R, T - 1), T, pas))
        dernier = max(0, T - 1 - R)
        if coords[-1] + R < T - 1 and dernier not in coords:
            coords.append(dernier)
        return [(x, y) for x in coords for y in coords]

    def _age_zone(self, w):
        """Âge moyen de l'information sur la fenêtre de vision autour de w
        (une case jamais vue vaut AGE_PLAFOND_EXPLO)."""
        R, T = self.RAYON, self.taille
        x0, x1 = max(0, w[0] - R), min(T, w[0] + R + 1)
        y0, y1 = max(0, w[1] - R), min(T, w[1] + R + 1)
        sub = self.carte.derniere_visite[y0:y1, x0:x1]
        ages = np.where(sub >= 0, self.tick - sub, AGE_PLAFOND_EXPLO)
        return float(np.minimum(ages, AGE_PLAFOND_EXPLO).mean())

    def _choisir_waypoint(self):
        me = (self.x, self.y)
        meilleur, meilleur_cle = None, None
        for w in self.waypoints:
            if _cheb(me, w) <= SEUIL_ARRIVEE_EXPLO:
                continue
            repuls = sum(1.0 / (1.0 + math.hypot(w[0] - a[0], w[1] - a[1]))
                         for a in self.explo_autres)
            s = (self._age_zone(w)
                 - POIDS_DIST_EXPLO * _cheb(me, w)
                 - POIDS_REPULS_EXPLO * repuls
                 - POIDS_QUADRANT * math.hypot(w[0] - self.quadrant_centre[0],
                                               w[1] - self.quadrant_centre[1]))
            cle = (s, -w[0], -w[1])
            if meilleur_cle is None or cle > meilleur_cle:
                meilleur, meilleur_cle = w, cle
        return meilleur

    def _explorer(self, env):
        # Mode éco : batterie moyenne, on ne bouge qu'un tick sur deux
        if self.batterie < BATTERIE_ECO and self.tick % 2 == 1:
            return
        me = (self.x, self.y)
        if self.cible_explo is not None:
            if (_cheb(me, self.cible_explo) <= SEUIL_ARRIVEE_EXPLO
                    or self._age_zone(self.cible_explo) < AGE_ZONE_FRAICHE):
                self.cible_explo = None
        if self.cible_explo is None:
            self.cible_explo = self._choisir_waypoint()
            if self.cible_explo is not None:
                self._envoyer_claim_explo(self.cible_explo)
        if self.cible_explo is not None:
            self._avancer_vers(self.cible_explo)
            if self.tick % PERIODE_REEVALUATION == 0:
                self._envoyer_claim_explo(self.cible_explo)

    # ================================================================
    #  7. Messages sortants
    # ================================================================
    def _envoyer_claim(self, cell):
        self.claim_expire = self.tick + DUREE_CLAIM
        self.messages_sortants.append({
            "performative": "CLAIM", "sender": self.id,
            "receiver": "broadcast",
            "content": {"cell": cell, "expire": self.claim_expire},
            "timestamp": self.tick,
        })

    def _envoyer_claim_explo(self, cell):
        self.messages_sortants.append({
            "performative": "CLAIM", "sender": self.id,
            "receiver": "broadcast",
            "content": {"cell": cell, "expire": self.tick + DUREE_CLAIM_EXPLO,
                        "mode": "explo"},
            "timestamp": self.tick,
        })

    def _envoyer_request(self, cell):
        self.messages_sortants.append({
            "performative": "REQUEST", "sender": self.id,
            "receiver": "broadcast",
            "content": {"cell": cell, "batterie": self.batterie,
                        "intensite": float(self.carte.feu_connu[cell[1], cell[0]])},
            "timestamp": self.tick,
        })

    def _terrain_de(self, cases):
        return {c: int(self.carte.terrain_connu[c[1], c[0]]) for c in cases}

    def _envoyer_inform_nouvelles_cases(self, cases):
        if not cases:
            return
        self.messages_sortants.append({
            "performative": "INFORM", "sender": self.id,
            "receiver": "broadcast",
            "content": {
                "type": "nouvelles_cases",
                "cases": {c: float(self.carte.feu_connu[c[1], c[0]]) for c in cases},
                "terrain": self._terrain_de(cases),
            },
            "timestamp": self.tick,
        })

    def _envoyer_inform_disparues(self, cases):
        if not cases:
            return
        self.messages_sortants.append({
            "performative": "INFORM", "sender": self.id,
            "receiver": "broadcast",
            "content": {"type": "feux_disparus", "cases": list(cases)},
            "timestamp": self.tick,
        })

    def _partager_front(self):
        if not self.front_connu:
            return
        self.messages_sortants.append({
            "performative": "INFORM", "sender": self.id,
            "receiver": "broadcast",
            "content": {"type": "front", "front": dict(self.front_connu),
                        "terrain": self._terrain_de(self.front_connu)},
            "timestamp": self.tick,
        })

    def _partager_visites(self):
        dv = self.carte.derniere_visite
        masque = (dv >= 0) & (dv >= self.tick - DUREE_VISITES_PARTAGE)
        ys, xs = np.nonzero(masque)
        recentes = {(int(x), int(y)): int(dv[y, x]) for y, x in zip(ys, xs)}
        if recentes:
            self.messages_sortants.append({
                "performative": "INFORM", "sender": self.id,
                "receiver": "broadcast",
                "content": {"type": "visites_recentes", "visites": recentes},
                "timestamp": self.tick,
            })

    def preparer_messages(self):
        if self.tick % DUREE_VISITES_PARTAGE == 0:
            self._partager_visites()
        if self.front_connu and self.tick % PERIODE_REEVALUATION == 0:
            self._partager_front()
        msgs = self.messages_sortants
        self.messages_sortants = []
        for m in msgs:
            m["pos"] = (self.x, self.y)
        return msgs

    # ================================================================
    #  8. Tick logique complet
    # ================================================================
    def etape(self, env):
        if self.etat == "CRASH":
            return []

        self.tick += 1
        self.batterie = max(0.0, self.batterie - CONSO_BASE_PAR_TICK)

        self.lire_messages()

        case_actuelle = (self.x, self.y)
        doit_percevoir = (
            self.derniere_case_scan is None
            or case_actuelle != self.derniere_case_scan
            or (self.tick - self.dernier_scan_tick) >= PERIODE_SCAN_FORCE
        )
        if doit_percevoir:
            perception = self.percevoir(env)
            nouvelles = self.mettre_a_jour_carte(perception)
            self.derniere_case_scan = case_actuelle
            self.dernier_scan_tick  = self.tick

            if nouvelles:
                self._envoyer_inform_nouvelles_cases(nouvelles)
            if self._disparues:
                self._envoyer_inform_disparues(self._disparues)

        self._recalculer_front()

        self._decider_etat()
        if self.etat == "CRASH":
            return self.preparer_messages()

        # Anti-cible-fantôme (sauf cible reprise par relève, encore fraîche)
        if self.cible is not None and self.cible not in self.front_connu:
            relais_valide = (self.cible == self.cible_relais
                             and self.tick <= self.relais_expire)
            if not relais_valide:
                self.cible = None

        if self.etat == "IMMOBILE":
            self.batterie = min(BATTERIE_MAX, self.batterie + TAUX_RECHARGE)

        elif self.etat == "RECHARGE":
            self._avancer_vers(self.base_position)

        elif self.etat == "COUVERTURE":
            if self.cible is not None:
                d = math.hypot(self.cible[0] - self.x, self.cible[1] - self.y)
                if d <= SEUIL_ARRIVEE:
                    self.cible = None

            if self.cible is None:
                cible = self._choisir_cible()
                if cible is not None:
                    self.cible = cible
                    self._envoyer_claim(cible)

            if self.cible is not None:
                if (self.x, self.y) != self.cible:
                    self._avancer_vers(self.cible)
                if self.tick % PERIODE_REEVALUATION == 0:
                    self._envoyer_claim(self.cible)
            else:
                self._explorer(env)

        else:  # EXPLORATION
            self._explorer(env)

        return self.preparer_messages()

    # ================================================================
    #  9. Log
    # ================================================================
    def get_log_info(self):
        cible = f"{self.cible}" if self.cible is not None else "None"
        front_n   = len(self.front_connu)
        feu_connu = int((self.carte.feu_connu > 0).sum())
        return (f"  -> {self.id} | Pos:({self.x:2d},{self.y:2d}) "
                f"| {self.etat:11s} | Batt:{self.batterie:5.1f} "
                f"| Cible:{cible:>10s} "
                f"| Front:{front_n:2d} | Feu connu:{feu_connu:3d}")