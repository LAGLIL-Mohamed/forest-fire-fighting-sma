"""Environnement d'incendie : forêt, maisons, lac, base.

Modèle de feu (plus réaliste) :
- combustible variable par case (herbe sèche -> gros bois), maisons plus durables ;
- la consommation dépend de l'intensité et de l'humidité du sol ;
- l'intensité suit une courbe : montée, pic, déclin, puis braises ;
- propagation 8 directions (diagonales atténuées), vent, relief (le feu monte vite) ;
- le feu assèche les cases voisines (préchauffage) ;
- escarbilles : le vent fort peut porter des braises à 2-4 cases ;
- la pluie réduit l'intensité et la consommation ;
- coupe-feu humide : un arrosage préventif mouille des cases non brûlantes, ce qui
  réduit la contagion vers elles jusqu'à évaporation.
"""
import numpy as np

# ---------- Paramètres du modèle de feu ----------
SEUIL_CONTAGION    = 30.0     # intensité minimale pour contaminer un voisin
INTENSITE_ALLUMAGE = 5.0      # intensité d'une case qui vient de s'enflammer
INTENSITE_FOYER    = 50.0     # intensité d'un départ de feu (clic, foyer, auto)
CONSO_BASE         = 2.0      # consommation de carburant par tick (feu faible)
CONSO_INTENSITE    = 4.0      # consommation supplémentaire à intensité maximale
MONTEE_MAX         = 4.0      # croissance maximale de l'intensité par tick
DECLIN_MAX         = 3.0      # baisse maximale de l'intensité par tick (déclin)
DECLIN_BRAISES     = 3.0      # extinction lente quand le carburant est épuisé
FACTEUR_DIAGONALE  = 0.5      # une diagonale se propage moins qu'un voisin direct
SEUIL_ESCARBILLE   = 70.0     # intensité à partir de laquelle des braises s'envolent
PROBA_ESCARBILLE   = 0.02     # x force du vent, par case intense et par tick
SECHAGE_PRECHAUFFE = 0.003    # humidité perdue par tick près d'un feu intense
HUMIDITE_MIN       = 0.02
FORCE_PENTE        = 10.0     # sensibilité de la propagation au relief

# ---------- Coupe-feu humide (arrosage préventif) ----------
DECROISSANCE_MOUILLE = 0.015  # évaporation de la mouille par tick
MOUILLE_MAX          = 0.9    # un coupe-feu ne protège jamais à 100 %
MOUILLE_PAR_JET      = 0.6    # mouille ajoutée par un jet préventif

DIRS_CARDINALES = ((0, -1), (0, 1), (-1, 0), (1, 0))
DIRS_DIAGONALES = ((1, -1), (-1, -1), (1, 1), (-1, 1))


class EnvironnementIntelligent:
    def __init__(self, taille=30, seed=None):
        self.taille = taille
        self.rng = np.random.default_rng(seed)
        # Paramètres de difficulté (conservés lors d'un reset)
        self.niveau_humidite = 0.2
        self.vent_dir    = (1, 0)
        self.vent_force  = 0.5
        self.propagation = 1.0
        self.pluie = False
        self._generer_relief()
        self.reinitialiser([(10, 10, 3)])

    # ------------------------------------------------------------
    #  Génération de la carte
    # ------------------------------------------------------------
    def _generer_relief(self):
        """Quelques collines lisses (altitude entre 0 et 1), gardées entre deux parties."""
        t = self.taille
        yy, xx = np.mgrid[0:t, 0:t]
        alt = np.zeros((t, t))
        for _ in range(4):
            cx, cy = self.rng.uniform(0, t, 2)
            s = self.rng.uniform(t * 0.15, t * 0.30)
            h = self.rng.uniform(0.3, 1.0)
            alt += h * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
        m = alt.max()
        self.altitude = alt / m if m > 0 else alt

    def reinitialiser(self, foyers=()):
        t = self.taille
        # 0=Cendre, 1=Forêt, 2=Maison, 3=Eau, 4=Base
        self.type_terrain = np.ones((t, t), dtype=int)
        self.type_terrain[20:25, 5:10] = 3        # lac
        self.type_terrain[5:10, 20:25] = 2        # quartier
        self.type_terrain[14:17, 14:17] = 4       # base 3x3
        self.base_centre = (15, 15)

        self.initialiser_humidite()

        # Combustible variable : herbe sèche / broussaille / gros bois
        self.carburant = self.rng.uniform(80.0, 220.0, (t, t))
        maisons = self.type_terrain == 2
        self.carburant[maisons] = self.rng.uniform(120.0, 200.0, int(maisons.sum()))
        self.carburant[self.type_terrain == 3] = 0.0
        self.carburant[self.type_terrain == 4] = 0.0
        self.carburant_max = self.carburant.copy()

        self.feu_intensite = np.zeros((t, t), dtype=float)
        self.mouille = np.zeros((t, t), dtype=float)   # coupe-feu humide

        self.flammable_initial = int(np.isin(self.type_terrain, (1, 2)).sum())
        self.maisons_initial   = int((self.type_terrain == 2).sum())

        for x, y, n in foyers:
            self.ajouter_foyer(x, y, n)

    def initialiser_humidite(self):
        self.humidite = self.rng.uniform(self.niveau_humidite,
                                         self.niveau_humidite + 0.1,
                                         (self.taille, self.taille))
        self.humidite[self.type_terrain == 3] = 1.0
        self.humidite[self.type_terrain == 2] = 0.8
        self.humidite[self.type_terrain == 4] = 1.0

    # ------------------------------------------------------------
    #  Actions sur le feu
    # ------------------------------------------------------------
    def ajouter_feu(self, x, y):
        if not (0 <= x < self.taille and 0 <= y < self.taille):
            return False
        if self.type_terrain[y, x] in (1, 2) and self.carburant[y, x] > 0:
            if self.feu_intensite[y, x] == 0:
                self.feu_intensite[y, x] = INTENSITE_FOYER
            return True
        return False

    def ajouter_foyer(self, x, y, cote):
        for dy in range(cote):
            for dx in range(cote):
                self.ajouter_feu(x + dx, y + dy)

    def ajouter_feu_aleatoire(self):
        for _ in range(50):
            if self.ajouter_feu(int(self.rng.integers(0, self.taille)),
                                int(self.rng.integers(0, self.taille))):
                return True
        return False

    def eteindre(self, x, y, degats):
        """Action des pompiers : réduit le feu, humidifie la case et ses voisines."""
        if not (0 <= x < self.taille and 0 <= y < self.taille):
            return 0.0
        avant = self.feu_intensite[y, x]
        self.feu_intensite[y, x] = max(0.0, avant - degats)
        if degats > 0 and avant > 0:
            for dx, dy in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = x + dx, y + dy
                if (0 <= nx < self.taille and 0 <= ny < self.taille
                        and self.type_terrain[ny, nx] in (1, 2)):
                    self.humidite[ny, nx] = min(0.95, self.humidite[ny, nx] + 0.05)
        return float(self.feu_intensite[y, x])

    def arroser_preventif(self, x, y, quantite=1.0):
        """Mouille la case (x, y) et ses 8 voisines non brûlantes : la contagion
        vers ces cases est réduite tant que la mouille ne s'est pas évaporée.
        Retourne le nombre de cases mouillées."""
        n = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if (0 <= nx < self.taille and 0 <= ny < self.taille
                        and self.type_terrain[ny, nx] in (1, 2)
                        and self.feu_intensite[ny, nx] == 0):
                    self.mouille[ny, nx] = min(MOUILLE_MAX,
                                               self.mouille[ny, nx] + MOUILLE_PAR_JET * quantite)
                    n += 1
        return n

    # ------------------------------------------------------------
    #  Perception locale (utilisée par tous les agents)
    # ------------------------------------------------------------
    def percevoir(self, x, y, rayon=3):
        x0, x1 = max(0, x - rayon), min(self.taille, x + rayon + 1)
        y0, y1 = max(0, y - rayon), min(self.taille, y + rayon + 1)
        st = self.type_terrain[y0:y1, x0:x1]
        sf = self.feu_intensite[y0:y1, x0:x1]
        sh = self.humidite[y0:y1, x0:x1]
        cases, terrain, humid = set(), {}, {}
        for j in range(y1 - y0):
            for i in range(x1 - x0):
                c = (x0 + i, y0 + j)
                cases.add(c)
                terrain[c] = int(st[j, i])
                humid[c] = float(sh[j, i])
        feux = {(x0 + int(i), y0 + int(j)): float(sf[j, i])
                for j, i in np.argwhere(sf > 0)}
        return {"feux": feux, "terrain": terrain, "humidite": humid,
                "cases_vues": cases,
                "vent": {"dir": self.vent_dir, "force": self.vent_force}}

    # ------------------------------------------------------------
    #  Outils vectorisés
    # ------------------------------------------------------------
    def _decaler(self, m, dx, dy):
        """Décale le tableau m de (dx, dy) : la valeur de (x, y) arrive en (x+dx, y+dy)."""
        T = self.taille
        r = np.zeros_like(m)
        r[max(dy, 0):T + min(dy, 0), max(dx, 0):T + min(dx, 0)] = \
            m[max(-dy, 0):T + min(-dy, 0), max(-dx, 0):T + min(-dx, 0)]
        return r

    def _proba_dir(self, dx, dy):
        """Probabilité de contagion de chaque case depuis la direction (dx, dy) :
        humidité, vent (sous le vent = plus vite), relief (montée = plus vite)."""
        vx, vy = self.vent_dir
        base = (1.0 - self.humidite) * 0.03
        dot = dx * vx + dy * vy
        if dot > 0:
            p = base + self.vent_force * 0.10 * dot
        elif dot < 0:
            p = base * max(0.2, 1.0 - self.vent_force)
        else:
            p = base
        pente = self.altitude - self._decaler(self.altitude, dx, dy)   # >0 : on monte
        p = p * np.clip(1.0 + FORCE_PENTE * pente, 0.5, 2.5)
        if dx and dy:
            p = p * FACTEUR_DIAGONALE
        return np.minimum(0.9, p * self.propagation)

    # ------------------------------------------------------------
    #  Évolution du feu (un tick)
    # ------------------------------------------------------------
    def mettre_a_jour(self):
        # Évaporation du coupe-feu humide
        if self.mouille.any():
            self.mouille = np.maximum(0.0, self.mouille - DECROISSANCE_MOUILLE)

        T = self.taille
        feu = self.feu_intensite
        actif = feu > 0
        nouveau = feu.copy()

        # 1. Consommation : plus rapide si le feu est intense et le sol sec
        conso = CONSO_BASE + CONSO_INTENSITE * (feu / 100.0) * (1.0 - self.humidite)
        if self.pluie:
            conso = conso * 0.7
        self.carburant[actif] = np.maximum(0.0, self.carburant[actif] - conso[actif])

        # 2. Courbe d'intensité : pic quand il reste beaucoup de combustible,
        #    puis déclin progressif ; braises quand tout est consumé
        reste = np.clip(self.carburant / np.maximum(self.carburant_max, 1.0), 0.0, 1.0)
        cible_int = 100.0 * np.sqrt(reste) * (1.0 - 0.5 * self.humidite)
        brule = actif & (self.carburant > 0)
        delta = np.clip(cible_int - feu, -DECLIN_MAX, MONTEE_MAX)
        nouveau[brule] = np.clip(feu[brule] + delta[brule], 1.0, 100.0)

        braises = actif & ~brule
        nouveau[braises] -= DECLIN_BRAISES
        mort = braises & (nouveau <= 0)
        nouveau[mort] = 0.0
        cendre = mort & np.isin(self.type_terrain, (1, 2))
        self.type_terrain[cendre] = 0
        self.carburant[cendre] = 0.0

        flam = np.isin(self.type_terrain, (1, 2))
        source = feu > SEUIL_CONTAGION

        if source.any():
            # 3. Préchauffage : le sol près d'un feu intense se dessèche
            proche = np.zeros_like(source)
            for dx, dy in DIRS_CARDINALES:
                proche |= self._decaler(source, dx, dy)
            zone = proche & flam
            self.humidite[zone] = np.maximum(HUMIDITE_MIN,
                                             self.humidite[zone] - SECHAGE_PRECHAUFFE)

            # 4. Contagion aux 8 voisins (réduite par le coupe-feu humide)
            inflam = flam & (self.carburant > 0)
            for dx, dy in DIRS_CARDINALES + DIRS_DIAGONALES:
                cible = self._decaler(source, dx, dy) & inflam & (nouveau == 0)
                if cible.any():
                    proba = self._proba_dir(dx, dy)
                    if self.mouille.any():
                        proba = proba * (1.0 - self.mouille)
                    tirage = self.rng.random((T, T)) < proba
                    nouveau[cible & tirage] = INTENSITE_ALLUMAGE

            # 5. Escarbilles : braises portées par le vent à 2-4 cases
            if self.vent_force > 0:
                vx, vy = self.vent_dir
                for y, x in np.argwhere(feu > SEUIL_ESCARBILLE):
                    if self.rng.random() < PROBA_ESCARBILLE * self.vent_force:
                        d = int(self.rng.integers(2, 5))
                        nx, ny = x + vx * d, y + vy * d
                        if (0 <= nx < T and 0 <= ny < T and flam[ny, nx]
                                and self.carburant[ny, nx] > 0 and nouveau[ny, nx] == 0
                                and (self.mouille[ny, nx] == 0
                                     or self.rng.random() >= self.mouille[ny, nx])):
                            nouveau[ny, nx] = INTENSITE_ALLUMAGE

        # 6. Pluie : humidifie et affaiblit les feux
        if self.pluie:
            self.humidite[flam] = np.minimum(0.95, self.humidite[flam] + 0.004)
            m = nouveau > 0
            nouveau[m] = np.maximum(0.0, nouveau[m] - 3.0)

        self.feu_intensite = nouveau