import math
import numpy as np
from collections import deque, Counter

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

AGE_MAX_FEU   = 25
RAYON_COM     = 10
AGE_PLAFOND   = 50
POIDS_AGE     = 1.0
POIDS_DIST    = 0.3
POIDS_REPULS  = 15.0
MEMOIRE_CIBLES   = 4
PENALITE_RECENTE = 50.0

RAYON_VISION         = 3
AGE_PLAFOND_EXPLO    = 200
POIDS_DIST_EXPLO     = 1.5
POIDS_REPULS_EXPLO   = 40.0
POIDS_QUADRANT       = 0.5
DUREE_QUADRANT       = 40     # D4/D8 : le rappel de quadrant ne dure qu'au départ
DUREE_CLAIM_EXPLO    = 25
SEUIL_ARRIVEE_EXPLO  = 1
AGE_ZONE_FRAICHE     = 5
DELAI_RELAIS         = 6

# --- Anticipation (D1, D2, D3) ---
RAYON_RISQUE      = 12
POIDS_VENT_RISQUE = 1.0
POIDS_RISQUE      = 30.0
POIDS_RISQUE_EXPLO = 60.0
POIDS_SOUS_VENT   = 15.0
POIDS_BORD        = 8.0
POIDS_PRED        = 10.0
PERIODE_HIST      = 4
PERIODE_RISQUE    = 25
# --- Messages (D5, D6) ---
DELTA_INTENSITE   = 10.0
PERIODE_FRONT_CALME = 9
BONUS_ORPHELIN    = 40.0
DUREE_ORPHELIN    = 15
PERIODE_METEO     = 3      # envoi à l'Évaluateur de l'humidité / terrain / pluie vus

ABONNEMENTS = {"INFORM:front", "INFORM:nouvelles_cases", "INFORM:feux_disparus",
               "INFORM:visites_recentes", "CLAIM", "REQUEST"}

# --- Politique de décision paramétrable (apprentissage) ---
# Critères d'une cible : age, dist, repulsion, recente, risque, bord,
#                        sous_vent, prediction, orphelin, batterie, intensite
W_CIBLE_DEFAUT = np.array([POIDS_AGE, -POIDS_DIST, -POIDS_REPULS, -PENALITE_RECENTE,
                           POIDS_RISQUE, POIDS_BORD, POIDS_SOUS_VENT, POIDS_PRED,
                           BONUS_ORPHELIN, 0.0, 0.0])
ECHELLE_CIBLE  = np.array([50.0, 30.0, 3.0, 1.0, 1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
# Critères d'un point d'exploration : age_zone, dist, repulsion, risque, quadrant
W_EXPLO_DEFAUT = np.array([1.0, -POIDS_DIST_EXPLO, -POIDS_REPULS_EXPLO,
                           POIDS_RISQUE_EXPLO, -POIDS_QUADRANT])


def _cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _voisins4(m):
    r = np.zeros_like(m)
    r[1:, :] |= m[:-1, :]
    r[:-1, :] |= m[1:, :]
    r[:, 1:] |= m[:, :-1]
    r[:, :-1] |= m[:, 1:]
    return r


class CarteMemoire:
    def __init__(self, taille):
        self.taille          = taille
        self.derniere_visite = np.full((taille, taille), -1, dtype=int)
        self.terrain_connu   = np.full((taille, taille), -1, dtype=int)
        self.feu_connu       = np.zeros((taille, taille), dtype=float)
        self.feu_date        = np.full((taille, taille), -1, dtype=int)
        self.humidite_connue = np.full((taille, taille), np.nan)


class Drone:
    """Éclaireur / traqueur : batterie, négociation locale, anticipation du risque."""

    RAYON = RAYON_VISION

    def __init__(self, drone_id, x, y, taille, quadrant_centre,
                 base_position, bus=None, utiliser_quadrant=True):
        self.id              = drone_id
        self.taille          = taille
        self.x, self.y       = x, y
        self.base_position   = base_position
        self.quadrant_centre = quadrant_centre
        self.utiliser_quadrant = utiliser_quadrant
        self.bus             = bus
        if self.bus is not None:
            self.bus.enregistrer_agent(self.id, ABONNEMENTS)

        self.carte    = CarteMemoire(taille)
        self.tick     = 0
        self.batterie = BATTERIE_MAX
        self.derniere_case_scan = None
        self.dernier_scan_tick  = -999
        self.etat = "EXPLORATION"
        self.vent = ((1, 0), 0.5)

        # Politique de décision (remplaçable par une politique apprise)
        self.w_cible  = W_CIBLE_DEFAUT
        self.w_explo  = W_EXPLO_DEFAUT
        self.residuel = None          # fonction apprise optionnelle (features normalisées -> scores)

        self.waypoints   = self._calculer_waypoints()
        self._fenetres   = {w: self._fenetre(w) for w in self.waypoints}
        self.cible_explo = None
        self.explo_autres = {}

        self.cible           = None
        self.cibles_recentes = deque(maxlen=MEMOIRE_CIBLES)
        self.claim_expire    = 0
        self.claims_autres   = {}
        self._claim_emetteur = {}
        self.front_connu     = {}
        self._bord           = set()

        self.request_envoyee_tick = None
        self.cible_relais         = None
        self.relais_expire        = 0
        self.orphelins            = {}                  # D6 : zones lâchées par une relève
        self.stats_releve         = Counter()

        # cache / perf (D9)
        self._version = 0
        self._front_version = -1
        self._ages_tick = -1
        self._ages_cache = {}
        # risque / prédiction (D1-D3)
        self._maisons = []
        self._maisons_envoyees = 0
        self._risque_wp = {}
        self._risque_wp_tick = -999
        self._hist_front = deque(maxlen=3)
        self._centre_front = None
        self.vitesse_front = (0.0, 0.0)
        self._front_envoye = {}                         # D5 : delta

        self._disparues = []
        self._meteo = {}               # cell -> (humidité, terrain) vus depuis le dernier envoi
        self.pluie = False
        self.messages_sortants = []

    # ================================================================
    #  1. Perception et mémoire
    # ================================================================
    def percevoir(self, env):
        p = env.percevoir(self.x, self.y, self.RAYON)
        p["pluie"] = bool(getattr(env, "pluie", False))
        return p

    def mettre_a_jour_carte(self, perception):
        nouvelles = []
        self._disparues = []
        v = perception["vent"]
        self.vent = (tuple(v["dir"]), float(v["force"]))

        for x, y in perception["cases_vues"]:
            self.carte.derniere_visite[y, x] = self.tick
        for (x, y), t in perception["terrain"].items():
            self.carte.terrain_connu[y, x] = t
        for (x, y), h in perception.get("humidite", {}).items():
            self.carte.humidite_connue[y, x] = h
            self._meteo[(x, y)] = (float(h), int(perception["terrain"].get((x, y), -1)))
        self.pluie = bool(perception.get("pluie", False))

        for c in perception["cases_vues"]:
            if c not in perception["feux"]:
                if self.carte.feu_connu[c[1], c[0]] > 0:
                    self._disparues.append(c)
                self.carte.feu_connu[c[1], c[0]] = 0.0
        for (x, y), i in perception["feux"].items():
            if self.carte.feu_connu[y, x] == 0.0:
                nouvelles.append((x, y))
            self.carte.feu_connu[y, x] = i
            self.carte.feu_date[y, x] = self.tick
        if nouvelles or self._disparues or perception["feux"]:
            self._version += 1
        return nouvelles

    def _sur_base(self):
        return self.carte.terrain_connu[self.y, self.x] == 4

    def _distance_base(self):
        return _cheb((self.x, self.y), self.base_position)

    def _seuil_retour(self):
        return self._distance_base() * (CONSO_DEPLACEMENT + CONSO_BASE_PAR_TICK) \
               * MARGE_SECURITE + BATTERIE_SEUIL_CRITIQUE

    def _faisable(self, p):
        """D7 : l'aller-retour vers p doit rester dans la réserve."""
        aller_retour = _cheb((self.x, self.y), p) + _cheb(p, self.base_position)
        return (aller_retour * (CONSO_DEPLACEMENT + CONSO_BASE_PAR_TICK)
                * MARGE_SECURITE + BATTERIE_SEUIL_CRITIQUE) <= self.batterie

    # ================================================================
    #  2. Risque, prédiction, front
    # ================================================================
    def _maj_maisons(self):
        ys, xs = np.nonzero(self.carte.terrain_connu == 2)
        self._maisons = [(int(x), int(y)) for y, x in zip(ys, xs)]

    def _risque(self, p):
        """Proximité des maisons x exposition au vent (maison sous le vent de p)."""
        if not self._maisons:
            return 0.0
        (vx, vy), force = self.vent
        best = 0.0
        for h in self._maisons:
            d = _cheb(p, h)
            if d > RAYON_RISQUE:
                continue
            n = math.hypot(h[0] - p[0], h[1] - p[1]) or 1.0
            align = max(0.0, ((h[0] - p[0]) * vx + (h[1] - p[1]) * vy) / n)
            best = max(best, (1.0 - d / RAYON_RISQUE) * (1.0 + POIDS_VENT_RISQUE * force * align))
        return best

    def _risque_waypoints(self):
        """D2 : risque de chaque point de passage (maisons, vent, sécheresse)."""
        if self.tick - self._risque_wp_tick >= PERIODE_RISQUE:
            res = {}
            for w, (x0, x1, y0, y1) in self._fenetres.items():
                sub = self.carte.humidite_connue[y0:y1, x0:x1]
                v = sub[~np.isnan(sub)]
                sech = 1.0 - float(v.mean()) if v.size else 0.5
                res[w] = self._risque(w) * (0.5 + sech)
            self._risque_wp, self._risque_wp_tick = res, self.tick
        return self._risque_wp

    def _maj_vitesse_front(self):
        """D3 : vitesse du front estimée sur deux observations espacées."""
        if not self.front_connu:
            self._centre_front = None
            self._hist_front.clear()
            self.vitesse_front = (0.0, 0.0)
            return
        n = len(self.front_connu)
        cx = sum(c[0] for c in self.front_connu) / n
        cy = sum(c[1] for c in self.front_connu) / n
        self._centre_front = (cx, cy)
        if not self._hist_front or self.tick - self._hist_front[-1][0] >= PERIODE_HIST:
            self._hist_front.append((self.tick, cx, cy))
        if len(self._hist_front) >= 2:
            t0, x0, y0 = self._hist_front[0]
            t1, x1, y1 = self._hist_front[-1]
            dt = max(1, t1 - t0)
            self.vitesse_front = ((x1 - x0) / dt, (y1 - y0) / dt)

    def _bonus_pred(self, c):
        if self._centre_front is None:
            return 0.0
        vx, vy = self.vitesse_front
        v = math.hypot(vx, vy)
        if v < 0.05:
            return 0.0
        ux, uy = c[0] - self._centre_front[0], c[1] - self._centre_front[1]
        n = math.hypot(ux, uy)
        if n == 0:
            return 0.0
        return max(0.0, (ux * vx + uy * vy) / (n * v)) * min(1.0, v * 4)

    def _purger_claims(self):
        for cell in [c for c, e in self.claims_autres.items() if e <= self.tick]:
            del self.claims_autres[cell]
            self._claim_emetteur.pop(cell, None)
        for cell in [c for c, e in self.explo_autres.items() if e <= self.tick]:
            del self.explo_autres[cell]
        for cell in [c for c, e in self.orphelins.items() if e <= self.tick]:
            del self.orphelins[cell]

    def _recalculer_front(self):
        """D9 : front vectorisé et recalculé seulement si la carte a changé."""
        c = self.carte
        perime = (c.feu_connu > 0) & (self.tick - c.feu_date > AGE_MAX_FEU)
        if perime.any():
            c.feu_connu[perime] = 0.0
            self._version += 1
        self._purger_claims()
        if self._version == self._front_version and self.tick % 5:
            return
        self._front_version = self._version

        feu = c.feu_connu > 0
        if not feu.any():
            self.front_connu, self._bord = {}, set()
            self._maj_vitesse_front()
            return
        flam = (c.terrain_connu == 1) | (c.terrain_connu == 2)
        front = feu & _voisins4(flam)
        bord = front & _voisins4(flam & ~feu)
        self.front_connu = {(int(x), int(y)): float(c.feu_connu[y, x])
                            for y, x in zip(*np.nonzero(front))}
        self._bord = {(int(x), int(y)) for y, x in zip(*np.nonzero(bord))}
        self._maj_vitesse_front()

    # ================================================================
    #  3. Messages entrants
    # ================================================================
    def lire_messages(self):
        if self.bus is None:
            return
        for msg in self.bus.recevoir(self.id):
            self._traiter_message(msg)

    def _perd_conflit(self, cell, pos, sender):
        d_moi = math.hypot(cell[0] - self.x, cell[1] - self.y)
        d_autre = (math.hypot(cell[0] - pos[0], cell[1] - pos[1])
                   if pos is not None else float("inf"))
        return (d_autre, str(sender)) < (d_moi, self.id)

    def _traiter_message(self, msg):
        pos = msg.get("pos")
        if pos is not None and math.hypot(pos[0] - self.x, pos[1] - self.y) > RAYON_COM:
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
                    if 0 <= cx < self.taille and 0 <= cy < self.taille:
                        self.carte.feu_connu[cy, cx] = intensite
                        self.carte.feu_date[cy, cx] = self.tick
                self._version += 1
            elif t == "feux_disparus":
                date = msg.get("timestamp", self.tick)
                for cell in content.get("cases", ()):
                    cx, cy = tuple(cell)
                    if 0 <= cx < self.taille and 0 <= cy < self.taille \
                            and self.carte.feu_date[cy, cx] <= date:
                        self.carte.feu_connu[cy, cx] = 0.0
                self._version += 1
            elif t == "visites_recentes":
                for cell, tick in content.get("visites", {}).items():
                    cx, cy = cell
                    if 0 <= cx < self.taille and 0 <= cy < self.taille \
                            and tick > self.carte.derniere_visite[cy, cx]:
                        self.carte.derniere_visite[cy, cx] = tick

        elif perf == "CLAIM":
            cell = tuple(content.get("cell", ()))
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
            if self._claim_emetteur.get(cell) == sender:
                self.claims_autres.pop(cell, None)
                self._claim_emetteur.pop(cell, None)
            dist = math.hypot(cell[0] - self.x, cell[1] - self.y)
            disponible = (self.etat == "EXPLORATION"
                          or (self.etat == "COUVERTURE" and self.cible is None))
            peut = (disponible and self.batterie > 50.0 and dist < 20
                    and cell not in self.claims_autres and self._faisable(cell))
            cx, cy = cell
            if 0 <= cx < self.taille and 0 <= cy < self.taille \
                    and self.carte.feu_connu[cy, cx] == 0.0:
                self.carte.feu_connu[cy, cx] = float(content.get("intensite", 30.0)) or 30.0
                self.carte.feu_date[cy, cx] = self.tick
                self._version += 1
            if peut:
                self.stats_releve["acceptees"] += 1
                self.etat, self.cible = "COUVERTURE", cell
                self.cible_relais, self.relais_expire = cell, self.tick + DELAI_RELAIS
                self._envoyer_claim(cell)
                self.messages_sortants.append({
                    "performative": "ACCEPT", "sender": self.id, "receiver": sender,
                    "content": {"cell": cell}, "timestamp": self.tick})
            else:
                # D6 : réélection locale -> la zone lâchée devient prioritaire
                self.stats_releve["refusees"] += 1
                self.orphelins[cell] = self.tick + DUREE_ORPHELIN
                self.messages_sortants.append({
                    "performative": "REFUSE", "sender": self.id, "receiver": sender,
                    "content": {"cell": cell}, "timestamp": self.tick})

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
            if (self.etat == "COUVERTURE" and self.cible is not None
                    and self.request_envoyee_tick is None):
                self._envoyer_request(self.cible)
                self.request_envoyee_tick = self.tick
                self.stats_releve["demandees"] += 1
                self.cible = None
            self.etat = "RECHARGE"
            return
        self.etat = "COUVERTURE" if self.front_connu else "EXPLORATION"

    # ================================================================
    #  5. Choix de cible : score = w . features (+ résiduel appris)
    # ================================================================
    def _features_cible(self, c, claimed):
        (vx, vy), force = self.vent
        T, car = self.taille, self.carte
        d = math.hypot(c[0] - self.x, c[1] - self.y)
        age = min(self.tick - car.derniere_visite[c[1], c[0]], AGE_PLAFOND)
        repuls = sum(1.0 / (1.0 + math.hypot(c[0] - a[0], c[1] - a[1])) for a in claimed)
        n = (c[0] + vx, c[1] + vy)
        sous_vent = 0.0
        if (0 <= n[0] < T and 0 <= n[1] < T and car.terrain_connu[n[1], n[0]] in (1, 2)
                and car.feu_connu[n[1], n[0]] == 0):
            sous_vent = force
        return [age, d, repuls, 1.0 if c in self.cibles_recentes else 0.0,
                self._risque(c), 1.0 if c in self._bord else 0.0, sous_vent,
                self._bonus_pred(c), 1.0 if c in self.orphelins else 0.0,
                self.batterie / 100.0, self.front_connu.get(c, 0.0) / 100.0]

    def _choisir_cible(self):
        if not self.front_connu:
            return None
        claimed = set(self.claims_autres)
        candidates = [c for c in self.front_connu
                      if c not in claimed and c != (self.x, self.y) and self._faisable(c)]
        if not candidates:
            return None
        agent_rl = getattr(self, "agent_rl", None)
        i_regles = None
        if agent_rl is None or agent_rl.copie_regles:
            F = np.array([self._features_cible(c, claimed) for c in candidates], dtype=float)
            scores = F @ self.w_cible
            if self.residuel is not None:
                scores = scores + self.residuel(F / ECHELLE_CIBLE)
            i_regles = max(range(len(candidates)),
                           key=lambda k: (scores[k], -candidates[k][0], -candidates[k][1]))
        i = i_regles if agent_rl is None else agent_rl.choisir_cible(self, candidates, i_regles)
        cible = candidates[i]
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
        T, R = self.taille, self.RAYON
        pas = 2 * R + 1
        coords = list(range(min(R, T - 1), T, pas))
        dernier = max(0, T - 1 - R)
        if coords[-1] + R < T - 1 and dernier not in coords:
            coords.append(dernier)
        return [(x, y) for x in coords for y in coords]

    def _fenetre(self, w):
        R, T = self.RAYON, self.taille
        return (max(0, w[0] - R), min(T, w[0] + R + 1),
                max(0, w[1] - R), min(T, w[1] + R + 1))

    def _ages_waypoints(self):
        """D9 : âge moyen de tous les points de passage, calculé 1 fois/tick
        grâce à une table d'aires cumulées."""
        if self._ages_tick == self.tick:
            return self._ages_cache
        dv = self.carte.derniere_visite
        ages = np.minimum(np.where(dv >= 0, self.tick - dv, AGE_PLAFOND_EXPLO),
                          AGE_PLAFOND_EXPLO).astype(float)
        T = self.taille
        sat = np.zeros((T + 1, T + 1))
        sat[1:, 1:] = ages.cumsum(0).cumsum(1)
        res = {}
        for w, (x0, x1, y0, y1) in self._fenetres.items():
            s = sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]
            res[w] = float(s / ((y1 - y0) * (x1 - x0)))
        self._ages_cache, self._ages_tick = res, self.tick
        return res

    def _age_zone(self, w):
        return self._ages_waypoints()[w]

    def _choisir_waypoint(self):
        me = (self.x, self.y)
        ages = self._ages_waypoints()
        risques = self._risque_waypoints()
        gate = 1.0 if (self.utiliser_quadrant and self.tick < DUREE_QUADRANT) else 0.0
        cands, lignes = [], []
        for w in self.waypoints:
            if _cheb(me, w) <= SEUIL_ARRIVEE_EXPLO or not self._faisable(w):
                continue
            repuls = sum(1.0 / (1.0 + math.hypot(w[0] - a[0], w[1] - a[1]))
                         for a in self.explo_autres)
            quad = gate * math.hypot(w[0] - self.quadrant_centre[0],
                                     w[1] - self.quadrant_centre[1])
            cands.append(w)
            lignes.append([ages[w], _cheb(me, w), repuls, risques.get(w, 0.0), quad])
        if not cands:
            return None
        agent_rl = getattr(self, "agent_rl", None)
        i_regles = None
        if agent_rl is None or agent_rl.copie_regles:
            s = np.array(lignes, dtype=float) @ self.w_explo
            i_regles = max(range(len(cands)), key=lambda k: (s[k], -cands[k][0], -cands[k][1]))
        i = i_regles if agent_rl is None else agent_rl.choisir_explo(self, cands, i_regles)
        return cands[i]

    def _explorer(self, env):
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
            elif self.batterie < BATTERIE_OPPORTUNISTE:      # D7 : rien de faisable
                self._avancer_vers(self.base_position)
                return
        if self.cible_explo is not None:
            self._avancer_vers(self.cible_explo)
            if self.tick % PERIODE_REEVALUATION == 0:
                self._envoyer_claim_explo(self.cible_explo)

    # ================================================================
    #  7. Messages sortants
    # ================================================================
    def _msg(self, perf, receiver, content):
        self.messages_sortants.append({
            "performative": perf, "sender": self.id, "receiver": receiver,
            "content": content, "timestamp": self.tick})

    def _envoyer_claim(self, cell):
        self.claim_expire = self.tick + DUREE_CLAIM
        self._msg("CLAIM", "broadcast", {"cell": cell, "expire": self.claim_expire})

    def _envoyer_claim_explo(self, cell):
        self._msg("CLAIM", "broadcast", {"cell": cell, "mode": "explo",
                                         "expire": self.tick + DUREE_CLAIM_EXPLO})

    def _envoyer_request(self, cell):
        self._msg("REQUEST", "broadcast", {
            "cell": cell, "batterie": self.batterie,
            "intensite": float(self.carte.feu_connu[cell[1], cell[0]])})

    def _terrain_de(self, cases):
        return {c: int(self.carte.terrain_connu[c[1], c[0]]) for c in cases}

    def _vent_msg(self):
        return {"dir": self.vent[0], "force": self.vent[1]}

    def _envoyer_inform_nouvelles_cases(self, cases):
        if cases:
            self._msg("INFORM", "broadcast", {
                "type": "nouvelles_cases",
                "cases": {c: float(self.carte.feu_connu[c[1], c[0]]) for c in cases},
                "terrain": self._terrain_de(cases), "vent": self._vent_msg()})

    def _envoyer_inform_disparues(self, cases):
        if cases:
            self._msg("INFORM", "broadcast", {"type": "feux_disparus", "cases": list(cases)})

    def _partager_front(self):
        """D5 : delta si le front a changé, snapshot complet de temps en temps."""
        if not self.front_connu:
            self._front_envoye = {}
            return
        if self.tick % PERIODE_FRONT_CALME == 0:
            contenu = dict(self.front_connu)
        else:
            contenu = {c: i for c, i in self.front_connu.items()
                       if abs(i - self._front_envoye.get(c, -99.0)) >= DELTA_INTENSITE}
            if not contenu:
                return
        self._front_envoye.update(contenu)
        for c in [c for c in self._front_envoye if c not in self.front_connu]:
            del self._front_envoye[c]
        self._msg("INFORM", "broadcast", {
            "type": "front", "front": contenu,
            "terrain": self._terrain_de(contenu), "vent": self._vent_msg()})

    def _partager_maisons(self):
        if self._maisons and len(self._maisons) != self._maisons_envoyees:
            self._maisons_envoyees = len(self._maisons)
            self._msg("INFORM", "broadcast", {"type": "maisons", "cases": list(self._maisons)})

    def _partager_visites(self):
        dv = self.carte.derniere_visite
        masque = (dv >= 0) & (dv >= self.tick - DUREE_VISITES_PARTAGE)
        ys, xs = np.nonzero(masque)
        recentes = {(int(x), int(y)): int(dv[y, x]) for y, x in zip(ys, xs)}
        if recentes:
            self._msg("INFORM", "broadcast", {"type": "visites_recentes", "visites": recentes})

    def _partager_meteo(self):
        """INFORM meteo : humidité, terrain et pluie observés. Seul l'Évaluateur s'y abonne
        (les autres agents ne reçoivent rien de plus : leur comportement est inchangé)."""
        if not self._meteo:
            return
        hum = {c: h for c, (h, t) in self._meteo.items()}
        ter = {c: t for c, (h, t) in self._meteo.items()}
        self._meteo = {}
        self._msg("INFORM", "broadcast", {"type": "meteo", "humidite": hum,
                                          "terrain": ter, "pluie": self.pluie})

    def preparer_messages(self):
        if self.tick % DUREE_VISITES_PARTAGE == 0:
            self._partager_visites()
        if self.tick % PERIODE_REEVALUATION == 0:
            self._partager_front()
            self._partager_maisons()
        if self.tick % PERIODE_METEO == 0:
            self._partager_meteo()
        msgs, self.messages_sortants = self.messages_sortants, []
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

        case = (self.x, self.y)
        if (self.derniere_case_scan is None or case != self.derniere_case_scan
                or self.tick - self.dernier_scan_tick >= PERIODE_SCAN_FORCE):
            nouvelles = self.mettre_a_jour_carte(self.percevoir(env))
            self.derniere_case_scan, self.dernier_scan_tick = case, self.tick
            self._envoyer_inform_nouvelles_cases(nouvelles)
            self._envoyer_inform_disparues(self._disparues)
        if self.tick % PERIODE_RISQUE == 1:
            self._maj_maisons()

        self._recalculer_front()
        self._decider_etat()
        if self.etat == "CRASH":
            return self.preparer_messages()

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
            if self.cible is not None and \
                    math.hypot(self.cible[0] - self.x, self.cible[1] - self.y) <= SEUIL_ARRIVEE:
                self.cible = None
            if self.cible is None:
                cible = self._choisir_cible()
                if cible is not None:
                    self.cible = cible
                    self._envoyer_claim(cible)
            if self.cible is not None:
                self._avancer_vers(self.cible)
                if self.tick % PERIODE_REEVALUATION == 0:
                    self._envoyer_claim(self.cible)
            else:
                self._explorer(env)
        else:
            self._explorer(env)
        return self.preparer_messages()

    def get_log_info(self):
        cible = f"{self.cible}" if self.cible is not None else "None"
        return (f"  -> {self.id} | Pos:({self.x:2d},{self.y:2d}) "
                f"| {self.etat:11s} | Batt:{self.batterie:5.1f} "
                f"| Cible:{cible:>10s} | Front:{len(self.front_connu):2d} "
                f"| Feu connu:{int((self.carte.feu_connu > 0).sum()):3d}")