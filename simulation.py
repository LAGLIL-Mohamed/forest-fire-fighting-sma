"""Moteur unique : utilisé par la fenêtre (main.py) et par les scripts sans affichage."""
import random
import numpy as np

import config as C
from environnement import EnvironnementIntelligent
from message_bus import MessageBus
from agents.drone import Drone
from agents.evaluateur import Evaluateur
from agents.chef_unite import ChefUnite
from agents.camion import Camion
from agents.ravitailleur import Ravitailleur
from rl.politiques import PolitiqueDrone

DIRECTIONS_VENT = {"N": (0, -1), "S": (0, 1), "O": (-1, 0), "E": (1, 0)}
OFFSETS_BASE = [(-1, -1), (1, -1), (0, 1), (-1, 1), (1, 1),
                (0, -1), (-1, 0), (1, 0), (0, 0)]


class Simulation:
    def __init__(self, taille=C.TAILLE, equipe=None, scenario="Un foyer",
                 difficulte="Normal", seed=None, logger=None, politique_drone=None,
                 politique_camion=None, predicteur_eval=None, fusion_eval="max",
                 cerveau_eval=None, politique_chef=None, politique_ravitailleur=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.taille = taille
        self.logger = logger
        self.politique_drone = politique_drone      # None = règles d'origine
        self.politique_camion = politique_camion    # None = règles d'origine
        self.politique_ravitailleur = politique_ravitailleur   # None = règles d'origine
        self.predicteur_eval = predicteur_eval      # None = risque des règles (Évaluateur)
        self.politique_chef = politique_chef        # None = Chef à règles
        self.cerveau_eval = cerveau_eval            # None = Évaluateur à règles
        self.fusion_eval = fusion_eval              # "max" (règles, CNN) ou "cnn"
        self.scenarios = list(C.SCENARIOS)
        self.scenario_nom = scenario
        self.difficulte_nom = difficulte
        self.feux_auto_periode = 0
        self.chef_actif = True
        self._equipe_init = dict(equipe or C.EQUIPE_INITIALE)

        self.env = EnvironnementIntelligent(taille, seed)
        self.appliquer_difficulte(difficulte)
        self.reinitialiser(scenario)

    # ---------------- (Ré)initialisation ----------------
    def equipe(self):
        return {"drones": len(self.drones), "camions": len(self.camions),
                "ravitailleurs": len(self.ravitailleurs)}

    def reinitialiser(self, scenario=None):
        equipe = self.equipe() if hasattr(self, "drones") else dict(self._equipe_init)
        if scenario:
            self.scenario_nom = scenario
        self.env.reinitialiser(C.SCENARIOS.get(self.scenario_nom, []))

        self.bus = MessageBus()
        self.tick = 0
        self.evaluateur = Evaluateur("Evaluateur_1", bus=self.bus, chef_id="Chef_1",
                                     predicteur=self.predicteur_eval,
                                     fusion=self.fusion_eval,
                                     cerveau=self.cerveau_eval)
        self.chef = ChefUnite("Chef_1", bus=self.bus, evaluateur_id="Evaluateur_1",
                              cerveau=self.politique_chef)
        self.drones, self.camions, self.ravitailleurs = [], [], []
        self._cpt = {"drones": 0, "camions": 0, "ravitailleurs": 0}
        for type_, n in equipe.items():
            for _ in range(n):
                self._ajouter(type_, initial=True)

        self.drones_crashes = 0
        self.eau_consommee = 0.0
        self._camion_ticks = 0
        self._camion_ticks_actifs = 0
        self._cumul = {"interv": 0, "dist": 0, "cases": 0, "replans": 0}
        self._episode = False
        self._t_app = self._t_det = self._t_reac = None

    # ---------------- Politique des drones ----------------
    def definir_politique(self, politique):
        """None = règles d'origine. S'applique aussi aux drones déjà présents."""
        self.politique_drone = politique
        for d in self.drones:
            (politique or PolitiqueDrone.defaut()).appliquer(d)

    def definir_politique_camion(self, politique):
        """None = règles d'origine."""
        self.politique_camion = politique
        for c in self.camions:
            c.agent_rl = None
            if politique is not None:
                politique.appliquer(c)

    def definir_politique_ravitailleur(self, politique):
        """None = règles d'origine."""
        self.politique_ravitailleur = politique
        for r in self.ravitailleurs:
            r.agent_rl = None
            if politique is not None:
                politique.appliquer(r)

    def definir_cerveaux(self, cerveau_eval, politique_chef):
        """Évaluateur et Chef appris (None = règles). S'applique aussi aux agents déjà en jeu."""
        self.cerveau_eval = cerveau_eval
        self.politique_chef = politique_chef
        self.evaluateur.cerveau = cerveau_eval
        if cerveau_eval is not None:
            cerveau_eval.reinit()
        self.chef.cerveau = politique_chef

    # ---------------- Équipe dynamique ----------------
    def _centre_quadrant(self, i):
        T = self.taille
        q = T // 4
        return [(q, q), (T - 1 - q, q), (q, T - 1 - q), (T - 1 - q, T - 1 - q)][i % 4]

    def _ajouter(self, type_, initial=False):
        i = self._cpt[type_]
        self._cpt[type_] += 1
        bx, by = self.env.base_centre
        if type_ == "drones":
            centre = self._centre_quadrant(i)
            depart_quadrant = initial and i < 4
            x, y = centre if depart_quadrant else (bx, by)
            self.drones.append(Drone(f"Drone_{i + 1}", x, y, self.taille, centre,
                                     self.env.base_centre, self.bus,
                                     utiliser_quadrant=depart_quadrant))
            if self.politique_drone is not None:
                self.politique_drone.appliquer(self.drones[-1])
        elif type_ == "camions":
            ox, oy = OFFSETS_BASE[i % len(OFFSETS_BASE)]
            self.camions.append(Camion(f"Camion_{i + 1}", bx + ox, by + oy, self.taille,
                                       self.env.base_centre, self.bus,
                                       lac_position=C.LAC_POS))
            if self.politique_camion is not None:
                self.politique_camion.appliquer(self.camions[-1])
        elif type_ == "ravitailleurs":
            self.ravitailleurs.append(Ravitailleur(f"Rav_{i + 1}", bx, by, self.taille,
                                                   C.LAC_POS, self.bus))
            if self.politique_ravitailleur is not None:
                self.politique_ravitailleur.appliquer(self.ravitailleurs[-1])

    def _retirer(self, type_):
        liste = getattr(self, type_)
        if not liste:
            return
        agent = liste[-1]
        if type_ == "camions":
            libres = [c for c in liste if c.etat == "DISPONIBLE"]
            if libres:
                agent = libres[-1]
            self._cumul["interv"] += agent.ticks_intervention
            self._cumul["dist"] += agent.distance_parcourue
            self._cumul["cases"] += agent.nb_cases_eteintes
            self._cumul["replans"] += agent.nb_replans
        liste.remove(agent)
        self._desinscrire(agent.id)

    def _desinscrire(self, agent_id):
        self.bus.desenregistrer_agent(agent_id)
        self.chef.agent_retire(agent_id)

    def modifier_equipe(self, type_, delta):
        lo, hi = C.LIMITES[type_]
        n = len(getattr(self, type_))
        if delta > 0 and n < hi:
            self._ajouter(type_)
            return True
        if delta < 0 and n > lo:
            self._retirer(type_)
            return True
        return False

    def basculer_chef(self):
        """Scénario « perte du Chef » : les camions passent en mode autonome."""
        self.chef_actif = not self.chef_actif

    # ---------------- Difficulté ----------------
    def appliquer_difficulte(self, nom):
        p = C.DIFFICULTES[nom]
        env = self.env
        env.vent_force = p["vent_force"]
        env.niveau_humidite = p["humidite"]
        env.propagation = p["propagation"]
        env.initialiser_humidite()
        self.feux_auto_periode = p["feux_auto"]
        self.difficulte_nom = nom

    def regler(self, nom, sens):
        env = self.env
        if nom == "vent":
            env.vent_force = round(min(1.0, max(0.0, env.vent_force + 0.1 * sens)), 2)
        elif nom == "hum":
            env.niveau_humidite = round(min(0.8, max(0.0, env.niveau_humidite + 0.05 * sens)), 2)
            env.initialiser_humidite()
        elif nom == "prop":
            env.propagation = round(min(4.0, max(0.2, env.propagation + 0.2 * sens)), 1)
        elif nom == "auto":
            choix = C.FEUX_AUTO_CHOIX
            i = choix.index(self.feux_auto_periode) if self.feux_auto_periode in choix else 0
            self.feux_auto_periode = choix[max(0, min(len(choix) - 1, i + sens))]
        self.difficulte_nom = "Perso"

    def basculer_pluie(self):
        self.env.pluie = not self.env.pluie

    def definir_vent(self, code):
        if code in DIRECTIONS_VENT:
            self.env.vent_dir = DIRECTIONS_VENT[code]

    # ---------------- Tick ----------------
    def step(self):
        self.tick += 1
        env = self.env
        if self.tick % C.FEU_TICKS_PAR_MAJ == 0:
            env.mettre_a_jour()
        if self.feux_auto_periode and self.tick % self.feux_auto_periode == 0:
            env.ajouter_feu_aleatoire()

        for d in list(self.drones):
            self.bus.distribuer_messages(d.etape(env))
        for d in [d for d in self.drones if d.etat == "CRASH"]:
            self.drones.remove(d)
            self._desinscrire(d.id)
            self.drones_crashes += 1

        self.evaluateur.etape(env, self.bus.recevoir(self.evaluateur.id))
        if self.chef_actif:
            self.bus.distribuer_messages(self.chef.etape())
        else:
            self.bus.recevoir(self.chef.id)             # boîte vidée, aucune décision

        for c in self.camions:
            avant = c.eau
            self.bus.distribuer_messages(c.etape(env))
            if c.eau < avant:
                self.eau_consommee += avant - c.eau
            self._camion_ticks += 1
            if c.etat != "DISPONIBLE":
                self._camion_ticks_actifs += 1

        for r in self.ravitailleurs:
            self.bus.distribuer_messages(r.etape(env))

        self._maj_metriques()
        if self.logger is not None and self.tick % C.LOG_PERIODE == 0:
            self._log()

    def run(self, n):
        for _ in range(n):
            self.step()

    # ---------------- Métriques ----------------
    def _maj_metriques(self):
        feu = int((self.env.feu_intensite > 0).sum())
        if feu > 0 and not self._episode:
            self._episode = True
            self._t_app, self._t_det, self._t_reac = self.tick, None, None
        if feu == 0:
            self._episode = False
        if self._episode:
            if self._t_det is None and any((d.carte.feu_connu > 0).any() for d in self.drones):
                self._t_det = self.tick
            if self._t_reac is None and any(c.etat == "INTERVENTION" for c in self.camions):
                self._t_reac = self.tick

    def stats(self):
        env = self.env
        feu = int((env.feu_intensite > 0).sum())
        flam = int(np.isin(env.type_terrain, (1, 2)).sum())
        det = (self._t_det - self._t_app) if (self._t_det and self._t_app) else None
        reac = (self._t_reac - self._t_det) if (self._t_reac and self._t_det) else None
        occ = (100.0 * self._camion_ticks_actifs / self._camion_ticks
               if self._camion_ticks else 0.0)
        batt = (sum(d.batterie for d in self.drones) / len(self.drones)
                if self.drones else 0.0)
        cu = self._cumul
        return {
            "tick": self.tick,
            "feu_cases": feu,
            "cases_brulees": env.flammable_initial - flam,
            "surface_sauvee_pct": 100.0 * flam / max(1, env.flammable_initial),
            "maisons_restantes": int((env.type_terrain == 2).sum()),
            "maisons_initiales": env.maisons_initial,
            "delai_detection": det,
            "delai_reaction": reac,
            "eau_consommee": self.eau_consommee,
            "eau_livree": sum(r.eau_livree for r in self.ravitailleurs),
            "occupation_camions": occ,
            "temps_intervention": cu["interv"] + sum(c.ticks_intervention for c in self.camions),
            "distance_camions": cu["dist"] + sum(c.distance_parcourue for c in self.camions),
            "cases_eteintes": cu["cases"] + sum(c.nb_cases_eteintes for c in self.camions),
            "replans": cu["replans"] + sum(c.nb_replans for c in self.camions),
            "messages": self.bus.total_messages(),
            "messages_par_tick": self.bus.total_messages() / max(1, self.tick),
            "copies_messages": self.bus.nb_copies,
            "compteurs_perf": dict(self.bus.compteurs),
            "drones_crashes": self.drones_crashes,
            "batterie_moyenne": batt,
        }

    def _log(self):
        env = self.env
        cases = int((env.feu_intensite > 0).sum())
        info_feu = f"{cases} cases en feu (intensité totale: {float(env.feu_intensite.sum()):.0f})"
        lignes = [a.get_log_info() for a in
                  (*self.drones, *self.camions, *self.ravitailleurs)]
        lignes.append(self.chef.get_log_info())
        self.logger.log_tick(self.tick, info_feu, lignes, len(self.drones))