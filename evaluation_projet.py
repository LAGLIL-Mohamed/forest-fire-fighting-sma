"""Évaluation complète du projet (structure, agents, scénarios, performance, qualité).

  python evaluation_projet.py              # tout, 40 seeds pour la qualité
  python evaluation_projet.py --rapide     # sans scénarios ni qualité (quelques secondes)
  python evaluation_projet.py --seeds 100  # qualité sur 100 seeds (plus précis)

Statuts : OK = réussi | WARN = comportement douteux ou non démontré | FAIL = erreur.
Écrit rapport_evaluation.json.
"""
import os
import sys
import time
import json
import math
import argparse
from multiprocessing import Pool, cpu_count

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import config as C

# Coûts de référence (règles AVANT coupe-feu humide, seeds 1000000..1000099)
REF = [594.1, 177.7, 403.3, 34.5, 19.9, 963.4, 719.7, 391.2, 388.1, 10.4,
       206.6, 3.3, 387.6, 10.4, 63.2, 397.7, 1369.5, 345.9, 1105.5, 277.2,
       81.1, 965.0, 895.0, 512.2, 408.6, 870.0, 874.0, 63.9, 86.0, 871.2,
       49.7, 535.3, 708.2, 973.6, 154.7, 160.0, 3.4, 607.0, 936.8, 1055.0,
       1311.0, 107.6, 549.5, 965.7, 986.4, 62.0, 1177.7, 776.6, 12.5, 1318.0,
       1020.4, 384.6, 879.9, 103.4, 2.9, 195.6, 583.1, 429.6, 421.6, 867.2,
       792.8, 522.5, 474.3, 92.0, 1440.6, 560.4, 274.4, 1003.4, 49.9, 327.9,
       1299.2, 935.1, 588.8, 491.5, 895.8, 622.1, 1049.8, 232.5, 19.5, 643.4,
       1090.3, 1024.8, 1189.9, 15.7, 138.1, 3.5, 613.4, 66.3, 1345.7, 7.7,
       34.6, 7.5, 478.2, 1074.1, 1050.3, 894.7, 1245.2, 55.8, 484.7, 877.2]

TESTS = []
RAPPORT = {}
ARGS = None


class Avert(Exception):
    """Test non concluant : à examiner, sans être une erreur."""


def test(categorie, lent=False):
    def deco(f):
        nom = (f.__doc__ or f.__name__).strip().splitlines()[0]
        TESTS.append((categorie, nom, f, lent))
        return f
    return deco


def sim(scenario="Un foyer", seed=1, difficulte="Normal", equipe=None):
    from simulation import Simulation
    return Simulation(equipe=equipe, scenario=scenario, difficulte=difficulte, seed=seed)


# ====================================================================
#  1. STRUCTURE
# ====================================================================
@test("Structure")
def modules_et_parametres():
    """Modules importables et paramètres de config présents"""
    import importlib
    for m in ["environnement", "message_bus", "simulation", "agents.drone", "agents.camion",
              "agents.ravitailleur", "agents.chef_unite", "agents.evaluateur", "agents.navigation"]:
        importlib.import_module(m)
    for k in ("SEUIL_ALERTE", "MAX_ALERTES", "POIDS_MENACE", "MAX_CAMIONS_FOYER"):
        assert k in C.EVAL, f"config.EVAL sans {k}"
    for k in ("PERIODE_RELANCE", "SEUIL_CRITIQUE", "PERIODE_PING"):
        assert k in C.CHEF, f"config.CHEF sans {k}"
    return "9 modules et paramètres OK"


@test("Structure")
def chef_sans_effectif():
    """Le Chef n'a plus de limite de CFP liée à la flotte"""
    from agents.chef_unite import ChefUnite
    assert not hasattr(ChefUnite, "_slots_cfp"), "ancien _slots_cfp encore présent"
    assert not hasattr(ChefUnite(), "camions_connus"), "camions_connus encore utilisé"
    return "aucun couplage à l'effectif"


# ====================================================================
#  2. BUS
# ====================================================================
@test("Bus")
def abonnements_et_diffusion():
    """Abonnements : un agent ne reçoit que les types demandés, jamais ses propres messages"""
    from message_bus import MessageBus
    b = MessageBus()
    b.enregistrer_agent("A", None)
    b.enregistrer_agent("B", {"CFP"})
    b.enregistrer_agent("C", set())
    b.envoyer({"performative": "CFP", "sender": "A", "receiver": "broadcast", "content": {}})
    b.envoyer({"performative": "REQUEST", "sender": "A", "receiver": "broadcast",
               "content": {"type": "eau"}})
    assert len(b.recevoir("B")) == 1, "B doit recevoir uniquement le CFP"
    assert len(b.recevoir("C")) == 0, "C (aucun abonnement) ne doit rien recevoir"
    assert len(b.recevoir("A")) == 0, "l'émetteur ne reçoit pas son broadcast"
    b.envoyer({"performative": "INFORM", "sender": "A", "receiver": "C", "content": {}})
    assert len(b.recevoir("C")) == 1, "un message direct doit toujours arriver"
    return "filtrage correct"


# ====================================================================
#  3. ENVIRONNEMENT
# ====================================================================
def _env(seed, foyers=((10, 10, 3),)):
    from environnement import EnvironnementIntelligent
    e = EnvironnementIntelligent(30, seed)
    e.reinitialiser(list(foyers))
    return e


@test("Environnement")
def determinisme():
    """Même seed -> même évolution du feu"""
    a, b = _env(5), _env(5)
    for _ in range(60):
        a.mettre_a_jour()
        b.mettre_a_jour()
    assert np.array_equal(a.feu_intensite, b.feu_intensite), "feu différent à seed égale"
    assert np.array_equal(a.type_terrain, b.type_terrain)
    return "reproductible"


@test("Environnement")
def cycle_de_vie_du_feu():
    """Une case brûle, s'éteint puis devient cendre"""
    e = _env(2, [(10, 10, 1)])
    e.vent_force, e.propagation = 0.0, 0.2
    for _ in range(200):
        e.mettre_a_jour()
    cendres = int((e.type_terrain == 0).sum())
    assert cendres >= 1, "aucune case n'est devenue cendre"
    assert float(e.feu_intensite[10, 10]) == 0.0, "la case de départ brûle encore après 200 ticks"
    return f"{cendres} case(s) de cendre"


@test("Environnement")
def vent_pousse_le_feu():
    """Le feu s'étend plus loin sous le vent que contre le vent"""
    est, ouest = [], []
    for s in range(14):
        e = _env(s, [])
        e.vent_dir, e.vent_force, e.propagation = (1, 0), 1.0, 2.0
        e.ajouter_feu(8, 12)
        for _ in range(25):
            e.mettre_a_jour()
        touche = (e.type_terrain == 0) | (e.feu_intensite > 0)
        xs = np.nonzero(touche.any(axis=0))[0]
        est.append(max(int(xs.max()) - 8, 0))
        ouest.append(max(8 - int(xs.min()), 0))
    assert np.mean(est) > np.mean(ouest), f"est {np.mean(est):.1f} <= ouest {np.mean(ouest):.1f}"
    return f"extension moyenne : sous le vent {np.mean(est):.1f} contre {np.mean(ouest):.1f}"


@test("Environnement")
def extinction_et_pluie():
    """Arroser réduit le feu ; la pluie affaiblit les feux"""
    e = _env(1, [(10, 10, 1)])
    avant = float(e.feu_intensite[10, 10])
    reste = e.eteindre(10, 10, 20.0)
    assert reste < avant, "eteindre() sans effet"
    e2, e3 = _env(1, [(10, 10, 2)]), _env(1, [(10, 10, 2)])
    e3.pluie = True
    for _ in range(15):
        e2.mettre_a_jour()
        e3.mettre_a_jour()
    assert e3.feu_intensite.sum() < e2.feu_intensite.sum(), "la pluie n'a pas d'effet"
    return "arrosage et pluie efficaces"


@test("Environnement")
def coupe_feu_humide_ralentit_le_feu():
    """Coupe-feu humide : une ligne mouillée réduit la propagation et s'évapore"""
    brules = {}
    for mouille in (False, True):
        tot = []
        for s in range(12):
            e = _env(s, [])
            e.vent_dir, e.vent_force, e.propagation = (1, 0), 1.0, 2.0
            for y in range(6, 19):                      # ligne verticale à x = 14
                if mouille:
                    e.arroser_preventif(14, y)
            e.ajouter_foyer(10, 11, 2)
            for _ in range(20):
                e.mettre_a_jour()
            tot.append(int((e.feu_intensite[:, 15:] > 0).sum() + (e.type_terrain[:, 15:] == 0).sum()))
        brules[mouille] = float(np.mean(tot))
    assert brules[True] < brules[False], \
        f"coupe-feu sans effet : {brules[True]:.1f} >= {brules[False]:.1f} cases au-delà de la ligne"
    e = _env(1, [])
    e.arroser_preventif(5, 5)
    avant = float(e.mouille.sum())
    for _ in range(80):
        e.mettre_a_jour()
    assert avant > 0 and float(e.mouille.sum()) == 0.0, "la mouille ne s'évapore pas"
    return (f"cases atteintes derrière la ligne : {brules[True]:.1f} avec coupe-feu "
            f"contre {brules[False]:.1f} sans")


# ====================================================================
#  4. NAVIGATION
# ====================================================================
@test("Navigation")
def a_etoile_contourne_obstacles():
    """A* contourne un mur et atteint le but"""
    from agents.navigation import prochain_pas
    mur = {(5, y) for y in range(0, 12)}
    pos, but = (2, 5), (8, 5)
    for _ in range(80):
        p = prochain_pas(pos, but, 30, mur)
        if p is None:
            break
        assert p not in mur, "A* traverse un obstacle"
        pos = p
    assert pos == but, f"but non atteint (arrêt en {pos})"
    return "chemin valide autour du mur"


# ====================================================================
#  5. AGENTS
# ====================================================================
def _msg_front(cases, vent=((1, 0), 1.0)):
    return {"performative": "INFORM", "sender": "Drone_1", "receiver": "broadcast",
            "content": {"type": "front", "front": {c: 60.0 for c in cases},
                        "terrain": {c: 1 for c in cases},
                        "vent": {"dir": vent[0], "force": vent[1]}}}


@test("Agents")
def evaluateur_foyers_et_alerte():
    """Évaluateur : regroupe en foyers, ids stables, alerte si maison menacée sous le vent"""
    from message_bus import MessageBus
    from agents.evaluateur import Evaluateur
    bus = MessageBus()
    ev = Evaluateur("Evaluateur_1", bus, "Chef_1")
    bus.enregistrer_agent("Chef_1", ())
    bus.enregistrer_agent("Camion_X", {"INFORM:alerte_maison"})
    a = [(10, 10), (11, 10), (10, 11), (11, 11)]
    b = [(25, 25), (26, 25)]
    ev.etape(None, [{"performative": "INFORM", "sender": "Drone_1", "receiver": "Evaluateur_1",
                     "content": {"type": "maisons", "cases": [(18, 10)]}}])
    ev.etape(None, [_msg_front(a + b)])
    for _ in range(4):
        ev.etape(None, [_msg_front(a + b)])
    pri = [m for m in bus.recevoir("Chef_1") if m["content"].get("type") == "priorites"]
    assert pri, "aucune liste de priorités envoyée au Chef"
    foyers = pri[-1]["content"]["foyers"]
    assert len(foyers) == 2, f"2 foyers attendus, {len(foyers)} reçus"
    ids = {f["id"] for f in pri[0]["content"]["foyers"]}
    assert ids == {f["id"] for f in foyers}, "ids de foyers instables"
    menace = max(foyers, key=lambda f: f["risque"])
    alertes = [m for m in bus.recevoir("Camion_X") if m["content"].get("type") == "alerte_maison"]
    assert menace["risque"] >= C.EVAL["SEUIL_ALERTE"], f"risque trop faible ({menace['risque']:.2f})"
    assert alertes, "aucune alerte_maison diffusée aux camions"
    assert alertes[-1]["content"].get("maison"), "alerte_maison sans case `maison` (défense impossible)"
    return f"2 foyers, risque {menace['risque']:.2f}, {len(alertes)} alerte(s)"


def _chef_et_flotte(nb):
    from message_bus import MessageBus
    from agents.chef_unite import ChefUnite
    bus = MessageBus()
    chef = ChefUnite("Chef_1", bus, "Evaluateur_1")
    bus.enregistrer_agent("Evaluateur_1", None)
    for i in range(nb):
        bus.enregistrer_agent(f"Camion_{i}", {"CFP"})
    foyer = {"id": "F1", "centre": (10, 10), "taille": 4, "intensite": 200.0, "score": 50.0,
             "type": "FORET", "cases": [(10, 10)], "bord": [(10, 10)], "besoin": 2,
             "risque": 0.0, "croissance": 0.0, "confiance": 1.0}
    bus.envoyer({"performative": "INFORM", "sender": "Evaluateur_1", "receiver": "Chef_1",
                 "content": {"type": "priorites", "foyers": [foyer]}})
    return bus, chef, chef.etape()


@test("Agents")
def chef_independant_de_leffectif():
    """Chef : mêmes appels d'offres quel que soit le nombre de camions"""
    nb = []
    for flotte in (0, 3, 10):
        _, _, out = _chef_et_flotte(flotte)
        cfp = [m for m in out if m["performative"] == "CFP"]
        nb.append((len(cfp), cfp[0]["content"]["n"] if cfp else None))
    assert nb[0] == nb[1] == nb[2], f"CFP dépendants de la flotte : {nb}"
    assert nb[0] == (1, 2), f"1 CFP pour 2 camions attendu, obtenu {nb[0]}"
    return "1 CFP (n=2) avec 0, 3 ou 10 camions"


@test("Agents")
def chef_attribue_exactement_le_besoin():
    """Chef : accepte exactement `besoin` camions, les moins coûteux"""
    bus, chef, out = _chef_et_flotte(4)
    for i in range(4):
        bus.envoyer({"performative": "PROPOSE", "sender": f"Camion_{i}", "receiver": "Chef_1",
                     "content": {"foyer": "F1", "distance": i + 1, "cout": float(i + 1),
                                 "eau": 100.0}})
    accept = []
    for _ in range(4):
        accept += [m for m in chef.etape() if m["performative"] == "ACCEPT-PROPOSAL"]
    gagnants = {m["receiver"] for m in accept}
    assert gagnants == {"Camion_0", "Camion_1"}, f"gagnants inattendus : {gagnants}"
    return "2 camions les moins coûteux retenus"


@test("Agents")
def camion_repond_et_eteint():
    """Camion : répond au CFP, éteint des cases d'un foyer et consomme de l'eau"""
    from message_bus import MessageBus
    from agents.camion import Camion
    env = _env(1, [(18, 11, 2)])
    bus = MessageBus()
    cam = Camion("Camion_1", 15, 15, 30, (15, 15), bus, lac_position=C.LAC_POS)
    cases = [(18, 11), (19, 11), (18, 12), (19, 12)]
    bus.envoyer({"performative": "CFP", "sender": "Chef_1", "receiver": "broadcast",
                 "content": {"foyer": "F1", "centre": (18, 11), "bord": cases, "score": 50, "n": 1}})
    propose = [m for m in cam.etape(env) if m["performative"] == "PROPOSE"]
    assert propose and propose[0]["content"]["foyer"] == "F1", "pas de PROPOSE au CFP"
    bus.envoyer({"performative": "ACCEPT-PROPOSAL", "sender": "Chef_1", "receiver": "Camion_1",
                 "content": {"foyer": "F1", "centre": (18, 11), "cases": cases, "bord": cases}})
    for _ in range(90):
        env.mettre_a_jour()
        bus.distribuer_messages(cam.etape(env))
    assert cam.nb_cases_eteintes >= 1, "aucune case éteinte en 90 ticks"
    return f"{cam.nb_cases_eteintes} case(s) éteinte(s), {cam.ticks_intervention} ticks d'arrosage"


@test("Agents")
def camions_volontaires_un_seul_part():
    """Négociation : face à une alerte (besoin 1), seul le camion le plus proche part"""
    from message_bus import MessageBus
    from agents.camion import Camion
    env = _env(1, [(18, 11, 2)])
    bus = MessageBus()
    proche = Camion("Camion_1", 15, 15, 30, (15, 15), bus, lac_position=C.LAC_POS)
    loin = Camion("Camion_2", 3, 3, 30, (15, 15), bus, lac_position=C.LAC_POS)
    cases = [(18, 11), (19, 11), (18, 12), (19, 12)]
    # risque 0.3 : sous le seuil de défense, donc test du combat spontané seul
    bus.envoyer({"performative": "INFORM", "sender": "Evaluateur_1", "receiver": "broadcast",
                 "content": {"type": "alerte_maison", "foyer": "F1", "centre": (18, 11),
                             "cases": cases, "bord": cases, "besoin": 1, "risque": 0.3,
                             "maison": (21, 8)}})
    for _ in range(6):
        for c in (proche, loin):
            bus.distribuer_messages(c.etape(env))
    assert proche.etat != "DISPONIBLE", "le camion proche n'est pas parti"
    assert loin.etat == "DISPONIBLE", "le camion lointain est parti aussi (doublon)"
    return "accord sans Chef : un seul camion engagé"


@test("Agents")
def defense_coupe_feu():
    """Défense : un seul camion mouille une ligne entre le feu et la maison menacée"""
    from message_bus import MessageBus
    from agents.camion import Camion
    env = _env(1, [(14, 10, 2)])
    bus = MessageBus()
    proche = Camion("Camion_1", 15, 15, 30, (15, 15), bus, lac_position=C.LAC_POS)
    loin = Camion("Camion_2", 3, 3, 30, (15, 15), bus, lac_position=C.LAC_POS)
    bord = [(14, 10), (15, 10), (14, 11), (15, 11)]
    bus.envoyer({"performative": "INFORM", "sender": "Evaluateur_1", "receiver": "broadcast",
                 "content": {"type": "alerte_maison", "foyer": "F1", "centre": (14, 10),
                             "cases": bord, "bord": bord, "besoin": 1, "risque": 0.7,
                             "maison": (21, 9)}})
    mouille_max = 0.0
    for _ in range(70):
        env.mettre_a_jour()
        for c in (proche, loin):
            bus.distribuer_messages(c.etape(env))
        mouille_max = max(mouille_max, float(env.mouille.sum()))
    assert mouille_max > 0, "aucune case mouillée : le coupe-feu n'a pas été réalisé"
    assert loin.defense is None, "deux camions en défense alors que besoin = 1"
    return f"coupe-feu humide posé (mouille cumulée max {mouille_max:.1f})"


@test("Agents")
def ravitailleurs_pas_de_doublon():
    """Deux ravitailleurs, un camion en demande : un seul livre"""
    from message_bus import MessageBus
    from agents.ravitailleur import Ravitailleur
    env = _env(1, [])
    bus = MessageBus()
    r1 = Ravitailleur("Rav_1", 15, 15, 30, C.LAC_POS, bus)
    r2 = Ravitailleur("Rav_2", 15, 15, 30, C.LAC_POS, bus)
    bus.enregistrer_agent("Camion_9", None)
    bus.envoyer({"performative": "REQUEST", "sender": "Camion_9", "receiver": "broadcast",
                 "content": {"type": "eau", "position": (9, 15), "eau": 0.0, "capacite": 100.0}})
    for _ in range(18):
        for r in (r1, r2):
            bus.distribuer_messages(r.etape(env))
    livreurs = [r.id for r in (r1, r2) if r.eau_livree > 0]
    assert len(livreurs) == 1, f"livraisons par {livreurs} (un seul attendu)"
    return f"livré par {livreurs[0]} uniquement"


@test("Agents")
def drones_couvrent_la_carte():
    """Drones : couverture de la carte sans feu, sans crash"""
    s = sim("Sans feu", seed=3)
    s.run(250)
    vu = np.zeros((30, 30), bool)
    for d in s.drones:
        vu |= d.carte.derniere_visite >= 0
    part = float(vu.mean())
    assert s.drones_crashes == 0, f"{s.drones_crashes} drone(s) crashé(s)"
    assert part >= 0.6, f"couverture trop faible : {100 * part:.0f}%"
    if part < 0.85:
        raise Avert(f"couverture moyenne : {100 * part:.0f}% (cible : 85%)")
    return f"{100 * part:.0f}% de la carte vue en 250 ticks"


# ====================================================================
#  6. SCÉNARIOS DE LA FICHE
# ====================================================================
def _risque_max(vent, seeds=(5, 6, 7)):
    v = []
    for sd in seeds:
        s = sim("Près maisons", seed=sd)
        s.definir_vent(vent)
        s.env.vent_force = 0.9
        m = 0.0
        for _ in range(80):
            s.step()
            for f in s.evaluateur.foyers:
                m = max(m, f["risque"])
        v.append(m)
    return float(np.mean(v))


@test("Scénarios", lent=True)
def vent_vers_les_maisons():
    """Vent vers les maisons : le risque calculé est plus élevé que vent opposé"""
    vers, contre = _risque_max("E"), _risque_max("O")
    assert vers > contre, f"risque vers maisons {vers:.2f} <= contre {contre:.2f}"
    return f"risque max : {vers:.2f} (vent vers les maisons) contre {contre:.2f}"


@test("Scénarios", lent=True)
def perte_du_chef():
    """Perte du Chef : les camions passent en mode autonome et continuent"""
    s = sim("3 foyers", seed=7, difficulte="Difficile")
    s.run(20)
    avant = s.stats()["cases_eteintes"]
    s.basculer_chef()
    s.run(130)
    apres = s.stats()["cases_eteintes"]
    assert any(c.autonome for c in s.camions), "aucun camion en mode autonome"
    if apres <= avant:
        raise Avert("autonomie activée mais aucune case éteinte ensuite (feu peut-être fini)")
    return f"{apres - avant} case(s) éteinte(s) sans Chef"


@test("Scénarios", lent=True)
def ajout_de_camions_en_cours():
    """Ajout de 3 camions en plein incendie : intégration sans réinitialisation"""
    s = sim("3 foyers", seed=8, difficulte="Difficile")
    s.run(40)
    n = len(s.camions)
    for _ in range(3):
        s.modifier_equipe("camions", +1)
    s.run(80)
    assert len(s.camions) == n + 3 and s.tick == 120, "la partie a été réinitialisée"
    actifs = [c for c in s.camions[n:] if c.distance_parcourue > 0 or c.ticks_intervention > 0]
    if not actifs:
        raise Avert("aucun nouveau camion n'a agi (feu peut-être déjà éteint)")
    return f"{len(actifs)}/3 nouveaux camions engagés"


@test("Scénarios", lent=True)
def plusieurs_foyers():
    """Plusieurs foyers éloignés : détectés et camions répartis"""
    s = sim("3 foyers", seed=9, equipe={"drones": 4, "camions": 4, "ravitailleurs": 1})
    mf = ma = 0
    for _ in range(120):
        s.step()
        mf = max(mf, len(s.evaluateur.foyers))
        ma = max(ma, len(s.chef.agents_assignes))
    assert mf >= 2, f"un seul foyer identifié au maximum ({mf})"
    if ma < 2:
        raise Avert(f"foyers détectés ({mf}) mais camions jamais répartis sur 2 foyers")
    return f"{mf} foyers détectés, camions répartis sur {ma} foyers"


@test("Scénarios", lent=True)
def retrait_de_drones():
    """Retrait de drones : le système continue et détecte un nouveau feu"""
    s = sim("Sans feu", seed=4)
    s.run(60)
    for _ in range(3):
        s.modifier_equipe("drones", -1)
    assert len(s.drones) == 1, "retrait incorrect"
    s.env.ajouter_feu_aleatoire()
    for t in range(250):
        s.step()
        if any((d.carte.feu_connu > 0).any() for d in s.drones):
            return f"feu détecté par le drone restant après {t + 1} ticks"
    raise Avert("le drone restant n'a pas détecté le feu en 250 ticks")


# ====================================================================
#  7. PERFORMANCE ET REPRODUCTIBILITÉ
# ====================================================================
@test("Performance")
def vitesse_de_simulation():
    """Vitesse sans affichage"""
    s = sim("3 foyers", seed=1)
    t0 = time.time()
    s.run(150)
    v = 150 / (time.time() - t0)
    assert v >= 40, f"trop lent : {v:.0f} ticks/s"
    if v < 100:
        raise Avert(f"{v:.0f} ticks/s (objectif : 100)")
    return f"{v:.0f} ticks/s"


@test("Performance")
def reproductibilite_de_la_simulation():
    """Même seed -> mêmes statistiques"""
    r = []
    for _ in range(2):
        s = sim("Un foyer", seed=11)
        s.run(120)
        st = s.stats()
        r.append((st["cases_brulees"], st["messages"], round(st["eau_consommee"], 3)))
    assert r[0] == r[1], f"résultats différents à seed égale : {r}"
    return f"identique : {r[0]}"


# ====================================================================
#  8. QUALITÉ CONTRE LA RÉFÉRENCE
# ====================================================================
def _jouer(seed):
    from rl import episode
    r = episode.jouer(None, seed)
    return {"seed": seed, "cout": r["cout"], "maisons": r["maisons_perdues"],
            "brulees": r["cases_brulees"], "eteintes": r["eteintes"],
            "delai": r.get("delai_det", float("nan"))}


_PARTIES = {}


def _toutes_les_parties(n):
    """Joue les n parties une seule fois, partagées entre les tests de qualité."""
    if n not in _PARTIES:
        seeds = [1_000_000 + i for i in range(n)]
        with Pool(max(1, min(4, cpu_count() - 1))) as pool:
            _PARTIES[n] = pool.map(_jouer, seeds, chunksize=1)
    return _PARTIES[n]


@test("Qualité", lent=True)
def cout_contre_reference():
    """Coût moyen contre la référence (mêmes seeds, comparaison appariée)"""
    n = min(ARGS.seeds, len(REF))
    parties = _toutes_les_parties(n)
    a = np.array([[p["cout"], p["maisons"], p["brulees"], p["eteintes"]] for p in parties])
    d = a[:, 0] - np.array(REF[:n])
    ic = 1.96 * d.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    RAPPORT["metriques"] = {"seeds": n, "cout_moy": float(a[:, 0].mean()),
                            "cout_ref_moy": float(np.mean(REF[:n])),
                            "diff": float(d.mean()), "ic95": float(ic),
                            "maisons_perdues": float(a[:, 1].mean()),
                            "cases_brulees": float(a[:, 2].mean()),
                            "eteintes": float(a[:, 3].mean())}
    txt = (f"coût {a[:, 0].mean():.1f} contre {np.mean(REF[:n]):.1f} "
           f"(écart {d.mean():+.1f} ± {ic:.1f}) ; maisons perdues {a[:, 1].mean():.1f}")
    assert d.mean() - ic <= 0, "RÉGRESSION : " + txt
    if d.mean() + ic < 0:
        return "AMÉLIORATION : " + txt
    return "stable : " + txt


@test("Qualité", lent=True)
def pire_cas_maisons():
    """Pire cas : part des parties où presque toutes les maisons sont perdues"""
    n = min(ARGS.seeds, len(REF))
    parties = _toutes_les_parties(n)
    lourdes = [p for p in parties if p["maisons"] >= 20]
    bonnes = [p for p in parties if p["maisons"] < 20]
    part = len(lourdes) / n

    def moy(L, k):
        vals = [p[k] for p in L if not math.isnan(p[k])]
        return float(np.mean(vals)) if vals else float("nan")

    cles = ("brulees", "eteintes", "delai")
    RAPPORT["pire_cas"] = {
        "part_catastrophes": part,
        "pires": sorted(parties, key=lambda p: -p["maisons"])[:10],
        "catastrophes": {k: moy(lourdes, k) for k in cles},
        "autres": {k: moy(bonnes, k) for k in cles}}
    c, o = RAPPORT["pire_cas"]["catastrophes"], RAPPORT["pire_cas"]["autres"]
    txt = (f"{100 * part:.0f}% de parties avec >=20 maisons perdues | "
           f"délai détection {c['delai']:.1f} contre {o['delai']:.1f} | "
           f"cases brûlées {c['brulees']:.0f} contre {o['brulees']:.0f} | "
           f"cases éteintes {c['eteintes']:.0f} contre {o['eteintes']:.0f}")
    assert part <= 0.30, "TROP DE CATASTROPHES : " + txt
    if part > 0.10:
        raise Avert(txt)
    return txt


# ====================================================================
#  EXÉCUTION
# ====================================================================
def lancer():
    resultats, points = [], 0.0
    cat_courante = None
    actifs = [t for t in TESTS if not (ARGS.rapide and t[3])]
    for cat, nom, f, _ in actifs:
        if cat != cat_courante:
            print(f"\n== {cat} ==")
            cat_courante = cat
        t0 = time.time()
        try:
            detail, st = f() or "", "OK"
        except Avert as e:
            detail, st = str(e), "WARN"
        except AssertionError as e:
            detail, st = str(e), "FAIL"
        except Exception as e:
            detail, st = f"{type(e).__name__}: {e}", "FAIL"
        points += {"OK": 1.0, "WARN": 0.5, "FAIL": 0.0}[st]
        print(f"[{st:4s}] {nom} ({time.time() - t0:.1f}s)\n        {detail}")
        resultats.append({"categorie": cat, "test": nom, "statut": st, "detail": detail})

    total = len(actifs)
    nb = {s: sum(r["statut"] == s for r in resultats) for s in ("OK", "WARN", "FAIL")}
    print("\n" + "=" * 60)
    print(f"Tests : {total} | OK {nb['OK']} | WARN {nb['WARN']} | FAIL {nb['FAIL']}")
    print(f"Avancement estimé : {100 * points / total:.0f}%  (OK = 1 point, WARN = 0,5)")
    if ARGS.rapide:
        print("Mode rapide : scénarios et qualité non exécutés.")
    RAPPORT.update({"resultats": resultats, "ok": nb["OK"], "warn": nb["WARN"],
                    "fail": nb["FAIL"], "score_pct": round(100 * points / total, 1)})
    with open("rapport_evaluation.json", "w", encoding="utf-8") as fh:
        json.dump(RAPPORT, fh, indent=2, ensure_ascii=False, default=float)
    print("Rapport : rapport_evaluation.json")
    return 1 if nb["FAIL"] else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapide", action="store_true", help="saute scénarios et qualité")
    ap.add_argument("--seeds", type=int, default=40, help="seeds du test de qualité (max 100)")
    ARGS = ap.parse_args()
    sys.exit(lancer())