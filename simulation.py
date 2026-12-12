import random
import numpy as np

from environnement import EnvironnementIntelligent
from message_bus import MessageBus
from agents.drone import Drone


QUADRANTS = ["N", "S", "E", "O"]
SEUIL_FRAIS = 15      # un front vu depuis <= 15 ticks est "frais"
FENETRE     = 50      # fenêtre glissante des métriques récentes


class Simulation:
    TICKS_PAR_UPDATE_FEU = 3

    def __init__(self, taille=30, nb_drones=4, seed=None, logger=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.taille = taille
        self.env = EnvironnementIntelligent(taille=taille)
        self.bus = MessageBus()
        self.tick = 0
        self.logger = logger

        self.tick_premier_feu_detecte = None
        self.ages_front = []
        self.ages_hors  = []
        self.pct_front_frais = []

        self._drone_counter = 0
        self._quadrant_counter = 0
        self.drones = []
        for _ in range(nb_drones):
            self.ajouter_drone()

    # ------------------------------------------------------------
    #  Quadrants
    # ------------------------------------------------------------
    def _centre_quadrant(self, nom):
        T = self.taille
        cx, cy = T // 2, T // 2
        if nom == "N": return (cx, cy // 2)
        if nom == "S": return (cx, T - cy // 2 - 1)
        if nom == "E": return (T - cx // 2 - 1, cy)
        if nom == "O": return (cx // 2, cy)
        return (cx, cy)

    def _position_depart(self, nom):
        T = self.taille
        cx, cy = T // 2, T // 2
        if nom == "N": return (cx, T - 2)
        if nom == "S": return (cx, 1)
        if nom == "E": return (1, cy)
        if nom == "O": return (T - 2, cy)
        return (cx, cy)

    # ------------------------------------------------------------
    #  Spawn / retrait
    # ------------------------------------------------------------
    def ajouter_drone(self):
        self._drone_counter += 1
        nom = QUADRANTS[self._quadrant_counter % 4]
        self._quadrant_counter += 1
        x, y = self._position_depart(nom)
        centre = self._centre_quadrant(nom)
        drone = Drone(
            f"Drone_{self._drone_counter}", x, y, self.taille,
            quadrant_centre=centre,
            base_position=self.env.base_centre,
            bus=self.bus,
        )
        self.drones.append(drone)

    def supprimer_drone(self):
        if len(self.drones) > 1:
            self.drones.pop()

    # ------------------------------------------------------------
    #  Tick logique
    # ------------------------------------------------------------
    def step(self):
        self.tick += 1
        if self.tick % self.TICKS_PAR_UPDATE_FEU == 0:
            self.env.mettre_a_jour()

        for drone in self.drones:
            for msg in drone.etape(self.env):
                self.bus.envoyer(msg)

        self.drones = [d for d in self.drones if d.etat != "CRASH"]

        if self.tick_premier_feu_detecte is None:
            if any((d.carte.feu_connu > 0).any() for d in self.drones):
                self.tick_premier_feu_detecte = self.tick

        self._mesurer_ages()

        if self.logger is not None and self.tick % self.TICKS_PAR_UPDATE_FEU == 0:
            self._log_tick()

    def _log_tick(self):
        cases = int((self.env.feu_intensite > 0).sum())
        tot   = float(self.env.feu_intensite.sum())
        info_feu = f"{cases} cases en feu (intensité totale: {tot:.0f})"
        info_drones = [d.get_log_info() for d in self.drones]
        self.logger.log_tick(self.tick, info_feu, info_drones, len(self.drones))

    def _mesurer_ages(self):
        """Mesure d'observateur externe (min des âges sur tous les drones).
        Ne doit JAMAIS être utilisée par les drones eux-mêmes."""
        feu_terrain = self.env.feu_intensite > 0
        front_terrain = np.zeros_like(feu_terrain)
        T = self.taille
        for y, x in np.argwhere(feu_terrain):
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < T and 0 <= nx < T:
                    if self.env.type_terrain[ny, nx] in (1, 2) and not feu_terrain[ny, nx]:
                        front_terrain[y, x] = True
                        break

        ages_front, ages_hors = [], []
        for y in range(T):
            for x in range(T):
                if front_terrain[y, x]:
                    cat = ages_front
                elif feu_terrain[y, x] or self.env.type_terrain[y, x] in (1, 2):
                    cat = ages_hors
                else:
                    continue
                vals = [self.tick - d.carte.derniere_visite[y, x]
                        for d in self.drones if d.carte.derniere_visite[y, x] >= 0]
                if vals:
                    cat.append(min(vals))

        if ages_front:
            self.ages_front.append(sum(ages_front) / len(ages_front))
            self.pct_front_frais.append(
                100.0 * sum(1 for a in ages_front if a <= SEUIL_FRAIS)
                / len(ages_front))
        if ages_hors:
            self.ages_hors.append(sum(ages_hors) / len(ages_hors))

    def run(self, n):
        for _ in range(n):
            self.step()

    @staticmethod
    def _moy(liste, n=None):
        if not liste:
            return None
        v = liste[-n:] if n else liste
        return sum(v) / len(v)

    def stats(self):
        return {
            "tick": self.tick,
            "nb_drones": len(self.drones),
            "feu_cases": int((self.env.feu_intensite > 0).sum()),
            "maisons_restantes": int((self.env.type_terrain == 2).sum()),
            "premier_feu_detecte": self.tick_premier_feu_detecte,
            # moyenne sur tout l'historique (compatibilité avec la vue)
            "age_moyen_front": self._moy(self.ages_front),
            "age_moyen_hors_front": self._moy(self.ages_hors),
            # métriques d'émergence (fenêtre glissante)
            "age_front_recent": self._moy(self.ages_front, FENETRE),
            "pct_front_frais": self._moy(self.pct_front_frais, FENETRE),
            "nb_batterie_basse": sum(1 for d in self.drones
                                     if d.batterie < 30),
        }