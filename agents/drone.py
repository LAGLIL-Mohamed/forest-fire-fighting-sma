import math
import random
import numpy as np
from collections import deque


# ---------- Paramètres ----------
BATTERIE_MAX            = 100.0
BATTERIE_SEUIL_CRITIQUE = 15.0    # réserve d'urgence incompressible
CONSO_DEPLACEMENT       = 0.15    # par déplacement (case)
CONSO_BASE_PAR_TICK     = 0.01    # consommation à l'arrêt (vol stationnaire)
TAUX_RECHARGE           = 4.0
MARGE_SECURITE          = 1.5
BATTERIE_REPRISE        = 95.0    # niveau de départ après recharge
BATTERIE_OPPORTUNISTE   = 70.0    # un drone qui passe sur la base sous ce niveau se recharge
BATTERIE_ECO            = 50.0    # en exploration, sous ce niveau : 1 déplacement sur 2
DUREE_CLAIM             = 15
PERIODE_REEVALUATION    = 3
DUREE_VISITES_PARTAGE   = 20
SEUIL_ARRIVEE           = 0.5
PERIODE_SCAN_FORCE      = 5       # re-scan même sans bouger (sécurité)

# --- Autonomie locale / émergence ---
AGE_MAX_FEU   = 25    # un feu non rafraîchi depuis N ticks est oublié
RAYON_COM     = 10    # portée de communication (cases) : pas de vision globale
AGE_PLAFOND   = 50    # plafonnement de l'âge dans le score de cible
POIDS_AGE     = 1.0   # attraction vers les zones peu vues
POIDS_DIST    = 0.3   # pénalité de distance
POIDS_REPULS  = 15.0  # répulsion vis-à-vis des cibles claimées par les voisins
MEMOIRE_CIBLES   = 4     # nb de dernières cibles retenues (anti ping-pong A-B-A)
PENALITE_RECENTE = 50.0  # pénalité pour une cible choisie récemment


class CarteMemoire:
    def __init__(self, taille):
        self.taille          = taille
        self.derniere_visite = np.full((taille, taille), -1, dtype=int)
        self.terrain_connu   = np.full((taille, taille), -1, dtype=int)
        self.feu_connu       = np.zeros((taille, taille), dtype=float)
        # tick de la dernière info sur le feu (vue OU reçue par message)
        self.feu_date        = np.full((taille, taille), -1, dtype=int)


class Drone:
    """Agent autonome : Éclaireur / Traqueur, batterie, négociation locale."""

    RAYON = 3

    def __init__(self, drone_id, x, y, taille, quadrant_centre,
                 base_position, bus=None):
        self.id              = drone_id
        self.taille          = taille
        self.x, self.y       = x, y
        self.base_position   = base_position
        self.quadrant_centre = quadrant_centre
        self.bus             = bus
        if self.bus is not None:
            self.bus.enregistrer_agent(self.id)   # boîte aux lettres

        self.carte    = CarteMemoire(taille)
        self.tick     = 0
        self.batterie = BATTERIE_MAX

        # Perception événementielle
        self.derniere_case_scan = None
        self.dernier_scan_tick  = -999

        # Machine à états
        self.etat = "EXPLORATION"

        # Exploration
        self.quadrant_atteint = (x, y) == quadrant_centre
        self.primary_sign = random.choice((-1, 1))
        self.shift_sign   = random.choice((-1, 1))
        self.primary_is_x = random.choice((True, False))

        # Couverture
        self.cible         = None
        self.cibles_recentes = deque(maxlen=MEMOIRE_CIBLES)
        self.claim_expire  = 0
        self.claims_autres = {}
        self.front_connu   = {}

        # Handover
        self.request_envoyee_tick = None

        # Messages
        self.messages_sortants = []

    # ================================================================
    #  1. Perception et mémoire
    # ================================================================
    def percevoir(self, env):
        return env.percevoir(self.x, self.y, self.RAYON)

    def mettre_a_jour_carte(self, perception):
        """Met à jour la mémoire. Retourne les NOUVELLES cases de feu vues."""
        nouvelles = []

        for c in perception["cases_vues"]:
            x, y = c
            self.carte.derniere_visite[y, x] = self.tick

        for c, t in perception["terrain"].items():
            x, y = c
            self.carte.terrain_connu[y, x] = t

        for c in perception["cases_vues"]:
            x, y = c
            if c not in perception["feux"]:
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
        # Les déplacements sont diagonaux (1 coup pour dx ET dy) :
        # le nombre de coups réel est la distance de Chebyshev, pas hypot.
        bx, by = self.base_position
        return max(abs(bx - self.x), abs(by - self.y))

    def _seuil_retour(self):
        cout_par_coup = CONSO_DEPLACEMENT + CONSO_BASE_PAR_TICK
        return self._distance_base() * cout_par_coup * MARGE_SECURITE \
               + BATTERIE_SEUIL_CRITIQUE

    # ================================================================
    #  2. Front (BFS) + péremption de l'information
    # ================================================================
    def _recalculer_front(self):
        # Oubli des feux non rafraîchis (ni vus, ni reçus récemment)
        perime = (self.carte.feu_connu > 0) & \
                 (self.tick - self.carte.feu_date > AGE_MAX_FEU)
        self.carte.feu_connu[perime] = 0.0

        for cell in list(self.claims_autres):
            if self.claims_autres[cell] <= self.tick:
                del self.claims_autres[cell]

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

    def _traiter_message(self, msg):
        # Communication locale : on ignore les émetteurs trop éloignés
        pos = msg.get("pos")
        if pos is not None and \
                math.hypot(pos[0] - self.x, pos[1] - self.y) > RAYON_COM:
            return

        perf    = msg.get("performative")
        content = msg.get("content", {}) or {}

        if perf == "INFORM":
            t = content.get("type")
            if t in ("front", "nouvelles_cases"):
                cases = content.get("front" if t == "front" else "cases", {})
                for cell, intensite in cases.items():
                    cell = tuple(cell)
                    cx, cy = cell
                    if not (0 <= cx < self.taille and 0 <= cy < self.taille):
                        continue
                    # Témoignage : on met à jour la carte et la date d'info.
                    # Le front est toujours recalculé localement au scan.
                    self.carte.feu_connu[cy, cx] = intensite
                    self.carte.feu_date[cy, cx]  = self.tick
            elif t == "visites_recentes":
                for cell, tick in content.get("visites", {}).items():
                    cx, cy = cell
                    if 0 <= cx < self.taille and 0 <= cy < self.taille:
                        if tick > self.carte.derniere_visite[cy, cx]:
                            self.carte.derniere_visite[cy, cx] = tick

        elif perf == "CLAIM":
            cell   = tuple(content.get("cell", ()))
            expire = content.get("expire", 0)
            if len(cell) == 2:
                self.claims_autres[cell] = max(
                    self.claims_autres.get(cell, 0), expire)
                if self.cible == cell:
                    # Conflit : la cible la plus proche la garde (égalité :
                    # id le plus petit). Sans départage, les deux drones la
                    # lâchent en même temps et personne ne la couvre.
                    d_moi = math.hypot(cell[0] - self.x, cell[1] - self.y)
                    d_autre = (math.hypot(cell[0] - pos[0], cell[1] - pos[1])
                               if pos is not None else float("inf"))
                    if (d_autre, str(msg.get("sender"))) < (d_moi, self.id):
                        self.cible = None

        elif perf == "REQUEST":
            cell = tuple(content.get("cell", ()))
            if len(cell) != 2:
                return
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
                self._envoyer_claim(cell)
                self.messages_sortants.append({
                    "performative": "ACCEPT", "sender": self.id,
                    "receiver": msg.get("sender"),
                    "content": {"cell": cell}, "timestamp": self.tick,
                })
            else:
                self.messages_sortants.append({
                    "performative": "REFUSE", "sender": self.id,
                    "receiver": msg.get("sender"),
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

        # Sur la base : recharge (ou recharge opportuniste si batterie < 70 %)
        if on_base and (self.etat in ("RECHARGE", "IMMOBILE")
                        or self.batterie < BATTERIE_OPPORTUNISTE):
            if self.batterie >= BATTERIE_REPRISE:
                self.etat = "COUVERTURE" if self.front_connu else "EXPLORATION"
                self.request_envoyee_tick = None
                self.quadrant_atteint = False
            else:
                self.etat = "IMMOBILE"
            return

        # Engagement : une fois en RECHARGE, on ne ressort pas avant la base.
        # (Sans ça, le seuil baisse en se rapprochant, le drone repart en
        # mission, puis redéclenche le retour : il oscille et gaspille.)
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
    #  5. Choix de cible : score local (âge + distance + répulsion)
    # ================================================================
    def _choisir_cible(self):
        if not self.front_connu:
            return None

        claimed = set(self.claims_autres.keys())
        # On exclut : les cases déjà claimées par un voisin (pas de
        # superposition) et la case sous le drone (sinon il reste planté
        # sur sa cible : tout ce qu'il voit a un âge ~0 et la distance 0
        # gagne toujours).
        candidates = [c for c in self.front_connu
                      if c not in claimed and c != (self.x, self.y)]
        if not candidates:
            return None     # tout est pris : le drone patrouille (cf. etape)

        def score(c):
            d   = math.hypot(c[0] - self.x, c[1] - self.y)
            age = self.tick - self.carte.derniere_visite[c[1], c[0]]
            age = min(age, AGE_PLAFOND)
            repuls = sum(1.0 / (1.0 + math.hypot(c[0] - a[0], c[1] - a[1]))
                         for a in claimed)
            # Anti ping-pong : une seule "dernière cible" ne suffit pas
            # (A->B->A passe à travers), on retient les N dernières.
            recente = PENALITE_RECENTE if c in self.cibles_recentes else 0.0
            return (POIDS_AGE * age - POIDS_DIST * d
                    - POIDS_REPULS * repuls - recente)

        # max du score ; départage déterministe par coordonnées
        cible = max(candidates, key=lambda c: (score(c), -c[0], -c[1]))
        self.cibles_recentes.append(cible)
        return cible

    # ================================================================
    #  6. Déplacement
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

    def _avancer_quadrant(self):
        if (self.x, self.y) == self.quadrant_centre:
            self.quadrant_atteint = True
            return
        self._avancer_vers(self.quadrant_centre)

    def _patrouille_quadrant(self, env):
        T = self.taille
        if self.primary_is_x:
            nx = self.x + self.primary_sign
            if 0 <= nx < T:
                return (nx, self.y)
            self.primary_sign *= -1
            for s in (self.shift_sign, -self.shift_sign):
                ny = self.y + s
                if 0 <= ny < T:
                    self.shift_sign = s
                    return (self.x, ny)
        else:
            ny = self.y + self.primary_sign
            if 0 <= ny < T:
                return (self.x, ny)
            self.primary_sign *= -1
            for s in (self.shift_sign, -self.shift_sign):
                nx = self.x + s
                if 0 <= nx < T:
                    self.shift_sign = s
                    return (nx, self.y)
        voisins = [(self.x + dx, self.y + dy)
                   for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        voisins = [(x, y) for x, y in voisins if 0 <= x < T and 0 <= y < T]
        return random.choice(voisins) if voisins else (self.x, self.y)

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

    def _envoyer_request(self, cell):
        self.messages_sortants.append({
            "performative": "REQUEST", "sender": self.id,
            "receiver": "broadcast",
            "content": {"cell": cell, "batterie": self.batterie},
            "timestamp": self.tick,
        })

    def _envoyer_inform_nouvelles_cases(self, cases):
        if not cases:
            return
        self.messages_sortants.append({
            "performative": "INFORM", "sender": self.id,
            "receiver": "broadcast",
            "content": {
                "type": "nouvelles_cases",
                "cases": {c: float(self.carte.feu_connu[c[1], c[0]])
                          for c in cases},
            },
            "timestamp": self.tick,
        })

    def _partager_front(self):
        if not self.front_connu:
            return
        self.messages_sortants.append({
            "performative": "INFORM", "sender": self.id,
            "receiver": "broadcast",
            "content": {"type": "front", "front": dict(self.front_connu)},
            "timestamp": self.tick,
        })

    def _partager_visites(self):
        recentes = {}
        for y in range(self.taille):
            for x in range(self.taille):
                t = self.carte.derniere_visite[y, x]
                if t >= self.tick - DUREE_VISITES_PARTAGE and t >= 0:
                    recentes[(x, y)] = int(t)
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
        # Position de l'émetteur : sert au filtrage par portée à la réception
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

        # ----- Perception événementielle -----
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

        # Le front est recalculé à chaque tick : la péremption et les
        # témoignages reçus doivent être pris en compte même sans scan.
        self._recalculer_front()

        self._decider_etat()
        if self.etat == "CRASH":
            return self.preparer_messages()

        # ----- Anti-cible-fantôme -----
        if self.cible is not None and self.cible not in self.front_connu:
            self.cible = None

        # ----- Action selon état -----
        if self.etat == "IMMOBILE":
            self.batterie = min(BATTERIE_MAX, self.batterie + TAUX_RECHARGE)

        elif self.etat == "RECHARGE":
            self._avancer_vers(self.base_position)

        elif self.etat == "COUVERTURE":
            # Cible atteinte : on en choisit une autre tout de suite,
            # le score d'âge écarte la case qu'on vient de voir.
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
                # Le CLAIM est renouvelé aussi en route : un voisin qui entre
                # dans la portée radio après le choix doit pouvoir l'entendre.
                if self.tick % PERIODE_REEVALUATION == 0:
                    self._envoyer_claim(self.cible)
            else:
                # Aucune cible libre (tout le front est claimé par des
                # voisins) : on patrouille au lieu de doubler un autre drone.
                self._explorer(env)

        else:  # EXPLORATION
            self._explorer(env)

        return self.preparer_messages()

    def _explorer(self, env):
        # Mode éco : batterie moyenne, on ne bouge qu'un tick sur deux
        if self.batterie < BATTERIE_ECO and self.tick % 2 == 1:
            return
        if not self.quadrant_atteint:
            self._avancer_quadrant()
        else:
            self._avancer_vers(self._patrouille_quadrant(env))

    # ================================================================
    #  9. Log (instrumentation)
    # ================================================================
    def get_log_info(self):
        cible = f"{self.cible}" if self.cible is not None else "None"
        front_n   = len(self.front_connu)
        feu_connu = int((self.carte.feu_connu > 0).sum())
        return (f"  -> {self.id} | Pos:({self.x:2d},{self.y:2d}) "
                f"| {self.etat:11s} | Batt:{self.batterie:5.1f} "
                f"| Cible:{cible:>10s} "
                f"| Front:{front_n:2d} | Feu connu:{feu_connu:3d}")