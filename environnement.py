import numpy as np
import random


class EnvironnementIntelligent:
    def __init__(self, taille=30):
        self.taille = taille
        # 0=Vide/Cendre, 1=Forêt, 2=Maison, 3=Eau, 4=Base
        self.type_terrain = np.ones((taille, taille), dtype=int)
        self.type_terrain[20:25, 5:10] = 3        # lac
        self.type_terrain[5:10, 20:25] = 2        # quartier
        self.type_terrain[14:17, 14:17] = 4       # base (3x3 au centre)

        self.base_centre = (15, 15)

        self.niveau_humidite = 0.2
        self.vent_dir = (1, 0)
        self.vent_force = 0.5

        self.initialiser_humidite()

        self.carburant = np.full((taille, taille), 100.0)
        self.carburant[self.type_terrain == 3] = 0
        self.carburant[self.type_terrain == 2] = 80
        self.carburant[self.type_terrain == 4] = 0      # base incombustible

        # --- NOUVEAU : Foyer initial de 3x3 pour forcer l'intervention ---
        self.feu_intensite = np.zeros((taille, taille), dtype=float)
        for dx in range(3):
            for dy in range(3):
                self.feu_intensite[10 + dy, 10 + dx] = 50.0

    def initialiser_humidite(self):
        self.humidite = np.random.uniform(
            self.niveau_humidite, self.niveau_humidite + 0.1, (self.taille, self.taille)
        )
        self.humidite[self.type_terrain == 3] = 1.0
        self.humidite[self.type_terrain == 2] = 0.8
        self.humidite[self.type_terrain == 4] = 1.0

    def ajouter_feu_aleatoire(self):
        x = random.randint(0, self.taille - 1)
        y = random.randint(0, self.taille - 1)
        if self.type_terrain[y, x] in (1, 2) and self.carburant[y, x] > 0:
            self.feu_intensite[y, x] = 50.0

    def eteindre(self, x, y, degats):
        """Action des pompiers : réduit l'intensité du feu d'une case."""
        if not (0 <= x < self.taille and 0 <= y < self.taille):
            return 0.0
        self.feu_intensite[y, x] = max(0.0, self.feu_intensite[y, x] - degats)
        return float(self.feu_intensite[y, x])

    def percevoir(self, x, y, rayon=3):
        resultat = {"feux": {}, "terrain": {}, "cases_vues": set(),
                    "vent": {"dir": self.vent_dir, "force": self.vent_force}}
        x_min, x_max = max(0, x - rayon), min(self.taille, x + rayon + 1)
        y_min, y_max = max(0, y - rayon), min(self.taille, y + rayon + 1)
        for vy in range(y_min, y_max):
            for vx in range(x_min, x_max):
                resultat["cases_vues"].add((vx, vy))
                resultat["terrain"][(vx, vy)] = int(self.type_terrain[vy, vx])
                if self.feu_intensite[vy, vx] > 0:
                    resultat["feux"][(vx, vy)] = float(self.feu_intensite[vy, vx])
        return resultat

    def mettre_a_jour(self):
        """Physique équilibrée : le feu s'épuise tout seul, les camions peuvent gagner."""
        nouveau_feu = self.feu_intensite.copy()
        for y in range(self.taille):
            for x in range(self.taille):
                if self.feu_intensite[y, x] > 0:
                    self.carburant[y, x] -= 5.0
                    
                    if self.carburant[y, x] > 0:
                        nouveau_feu[y, x] = min(100.0, nouveau_feu[y, x] + 2.0)
                    else:
                        nouveau_feu[y, x] -= 10.0
                        if nouveau_feu[y, x] <= 0:
                            nouveau_feu[y, x] = 0
                            if self.type_terrain[y, x] in (1, 2):
                                self.type_terrain[y, x] = 0
                                self.carburant[y, x] = 0
                                
                    if self.feu_intensite[y, x] > 30:
                        for vy, vx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                            if 0 <= vy < self.taille and 0 <= vx < self.taille:
                                if (self.type_terrain[vy, vx] in (1, 2)
                                        and self.carburant[vy, vx] > 0
                                        and nouveau_feu[vy, vx] == 0):
                                    prob = (1.0 - self.humidite[vy, vx]) * 0.02
                                    if (vx - x, vy - y) == self.vent_dir:
                                        prob += self.vent_force * 0.08
                                    if random.random() < prob:
                                        nouveau_feu[vy, vx] = 5.0
        self.feu_intensite = nouveau_feu