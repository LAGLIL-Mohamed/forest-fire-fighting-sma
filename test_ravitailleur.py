"""Banc d'essai "headless" du Ravitailleur.

- Cas précis : de FAUX camions (stubs) qui crient "à sec" et enregistrent
  ce qu'ils reçoivent.
- Intégration : un VRAI Camion, puis la boucle complète Chef + Camions +
  Ravitailleur (seul l'Évaluateur est simulé).

Usage :  python test_ravitailleur.py
"""
import random

import numpy as np

from environnement import EnvironnementIntelligent
from message_bus import MessageBus
from agents.camion import Camion
from agents.chef_unite import ChefUnite
from agents.ravitailleur import (Ravitailleur, DELAI_PEREMPTION_REQUETE,
                                SEUIL_DEPART_LAC, SEUIL_EAU_COURSE)
from test_chef import EvaluateurStub

LAC = (7, 22)


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


class CamionStub:
    """Camion "à sec" : redemande de l'eau toutes les 5 ticks jusqu'à servi."""

    def __init__(self, cid, x, y, bus):
        self.id, self.x, self.y, self.bus = cid, x, y, bus
        bus.enregistrer_agent(cid)
        self.besoin = True
        self.recus = []            # [(tick, quantite)]

    def etape(self, tick):
        for m in self.bus.recevoir(self.id):
            c = m.get("content", {})
            if m["performative"] == "INFORM" and c.get("type") == "ravitaillement":
                self.recus.append((tick, c["quantite"]))
                self.besoin = False
        if self.besoin and tick % 5 == 1:
            self.demander()

    def demander(self):
        self.bus.envoyer({"performative": "REQUEST", "sender": self.id,
                          "receiver": "broadcast",
                          "content": {"type": "eau", "position": (self.x, self.y)}})


class Monde:
    def __init__(self, stubs=(), rav_pos=(15, 15), seed=1, dynamique=False):
        random.seed(seed)
        np.random.seed(seed)
        self.env = EnvironnementIntelligent(30)
        self.env.feu_intensite[:] = 0.0
        self.bus = MessageBus()
        self.rav = Ravitailleur("Ravitailleur_1", rav_pos[0], rav_pos[1], 30,
                                LAC, self.bus)
        self.stubs = [CamionStub(f"Stub_{i + 1}", x, y, self.bus)
                      for i, (x, y) in enumerate(stubs)]
        self.tick = 0
        self.dynamique = dynamique
        self.etats = []
        self.log = []

    def step(self):
        self.tick += 1
        if self.dynamique and self.tick % 3 == 0:
            self.env.mettre_a_jour()
        for s in self.stubs:
            s.etape(self.tick)
        for m in self.rav.etape(self.env):
            self.log.append((self.tick, m))
            self.bus.envoyer(m)
        assert 0.0 <= self.rav.reservoir_eau <= self.rav.capacite_max, \
            f"réservoir hors bornes : {self.rav.reservoir_eau}"
        assert self.env.type_terrain[self.rav.y, self.rav.x] != 3, "dans le lac"
        self.etats.append(self.rav.etat)

    def run(self, n, until=None):
        for _ in range(n):
            self.step()
            if until and until():
                return True
        return until is None


# ---------------------------------------------------------------------
def test_requete_mise_en_route():
    """Un REQUEST arrive : le Ravitailleur se met en route et arrive à portée."""
    w = Monde(stubs=[(8, 8)])
    d0 = cheb((w.rav.x, w.rav.y), (8, 8))
    w.run(4)
    assert w.rav.etat == "EN_ROUTE" and w.rav.cible_camion["id"] == "Stub_1", w.rav.etat
    w.run(20, until=lambda: w.stubs[0].recus)
    assert w.stubs[0].recus, "aucun ravitaillement reçu"
    assert cheb((w.rav.x, w.rav.y), (8, 8)) <= 1, "transfert hors portée"
    print(f"[OK] REQUEST reçu -> EN_ROUTE, distance {d0} -> {cheb((w.rav.x, w.rav.y), (8, 8))}, transfert fait")


def test_transfert_et_retour_lac():
    """Transfert min(réservoir, 100) sans jeter d'eau ; file vide + réservoir
    non plein -> RETOUR_LAC, puis remplissage jusqu'au réservoir plein."""
    w = Monde(stubs=[(8, 8)])
    w.run(40, until=lambda: sum(q for _, q in w.stubs[0].recus) >= 100.0)
    total = sum(q for _, q in w.stubs[0].recus)
    assert total == 100.0, f"{total} livrés (100 attendus)"
    assert w.rav.reservoir_eau == 200.0, "ni 300 (rien retiré) ni 0 (tout vidé)"
    assert all(q <= 40.0 for _, q in w.stubs[0].recus), \
        f"transfert non étalé : {w.stubs[0].recus}"
    assert w.rav.etat in ("EN_ATTENTE", "RETOUR_LAC"), w.rav.etat
    w.step()
    assert w.rav.etat in ("RETOUR_LAC", "REMPLISSAGE"), w.rav.etat
    w.run(80, until=lambda: w.rav.reservoir_eau >= w.rav.capacite_max)
    assert w.rav.reservoir_eau == 300.0 and "REMPLISSAGE" in w.etats, w.rav.reservoir_eau
    w.step()
    assert w.rav.etat == "EN_ATTENTE", w.rav.etat
    print("[OK] Transfert étalé 100 (40/tick), réserve 200, retour au lac, remplissage jusqu'à 300")


def test_remplit_avant_de_partir():
    """La file attend mais le réservoir est bas : le Ravitailleur reste au lac, se
    remplit, et ne repart qu'avec au moins SEUIL_DEPART_LAC d'eau.

    C'est le défaut vu en jeu : il quittait le lac à 10-25 % et faisait des
    allers-retours sans fin."""
    w = Monde(stubs=[(25, 25)])
    w.rav.reservoir_eau = 30.0   # < SEUIL_EAU_COURSE : trop bas pour partir servir
    w.run(60, until=lambda: w.rav.etat == "REMPLISSAGE")
    assert w.rav.etat == "REMPLISSAGE", w.rav.etat
    n_avant = w.tick
    w.run(80, until=lambda: w.rav.etat == "EN_ROUTE")
    assert w.rav.etat == "EN_ROUTE", f"il ne repart pas vers le camion : {w.rav.etat}"
    assert w.tick - n_avant >= 4, "il est reparti sans remplir"
    assert w.rav.departs_lac, "aucun départ du lac enregistré"
    assert w.rav.departs_lac[-1] >= SEUIL_DEPART_LAC, w.rav.departs_lac
    assert w.rav.moyenne_depart_lac() >= SEUIL_EAU_COURSE
    print(f"[OK] Reste au lac, repart à {w.rav.departs_lac[-1]:.0f} d'eau "
          f"({w.tick - n_avant} ticks de remplissage)")


def test_plus_proche_en_premier():
    """Plusieurs demandes simultanées : le camion le plus proche est servi d'abord."""
    w = Monde(stubs=[(25, 5), (13, 13), (5, 5)])
    w.run(80, until=lambda: all(not s.besoin for s in w.stubs))
    ordre = [m["receiver"] for _, m in w.log
             if m["performative"] == "INFORM" and m["content"]["type"] == "ravitaillement"]
    assert ordre[0] == "Stub_2", f"le plus proche (Stub_2) doit passer en premier : {ordre}"
    assert set(ordre) == {"Stub_1", "Stub_2", "Stub_3"}, f"camions oubliés : {ordre}"
    print(f"[OK] Le plus proche d'abord. Ordre de service : {ordre}")


def test_reserve_basse_lac_puis_reprise():
    """Réserve épuisée en cours de file : fin de la course, puis RETOUR_LAC
    (même si la file n'est pas vide), remplissage, reprise de la file."""
    w = Monde(stubs=[(13, 13), (20, 10)])
    w.rav.reservoir_eau = 100.0
    w.run(200, until=lambda: w.rav.nb_livraisons >= 2
          and all(not s.besoin for s in w.stubs))
    assert all(not s.besoin for s in w.stubs), "file non vidée"
    assert sum(q for _, q in w.stubs[0].recus) == 100.0
    assert "RETOUR_LAC" in w.etats and "REMPLISSAGE" in w.etats, \
        "doit être passé par le lac entre les deux livraisons"
    eau2 = sum(q for _, q in w.stubs[1].recus)
    assert eau2 > 50.0, w.stubs[1].recus
    # le lac a bien été visité AVANT la 2e livraison
    t2 = w.stubs[1].recus[0][0]
    assert any(e == "REMPLISSAGE" for e in w.etats[:t2])
    print(f"[OK] Réserve vide -> lac -> reprise de la file (2e livraison : {eau2:.0f} d'eau)")


def test_pas_de_doublon():
    """Un camion qui redemande ne crée pas de doublon dans la file."""
    w = Monde()
    for i in range(5):
        w.rav.tick = i
        w.rav._recevoir_requete("Camion_9", {"position": (10, 10)})
    assert len(w.rav.file_attente) == 1
    w.rav._recevoir_requete("Camion_9", {"position": (11, 11)})
    assert len(w.rav.file_attente) == 1 and w.rav.file_attente[0]["pos"] == (11, 11)
    # une REQUEST de drone (relève, sans type "eau") est ignorée
    w.bus.envoyer({"performative": "REQUEST", "sender": "Drone_1", "receiver": "broadcast",
                   "content": {"cell": (5, 5), "batterie": 10.0}})
    w.step()
    assert all(e["id"] != "Drone_1" for e in w.rav.file_attente)
    assert w.rav.cible_camion is None or w.rav.cible_camion["id"] != "Drone_1"
    print("[OK] Pas de doublon dans la file ; REQUEST des drones (relève) ignorées")


def test_camion_parti_abandon():
    """Le camion ne redemande plus (parti) : on n'ira pas le ravitailler."""
    w = Monde(stubs=[(5, 5)], rav_pos=(25, 25))
    w.stubs[0].besoin = False
    w.stubs[0].demander()                     # une seule demande, jamais renouvelée
    w.run(DELAI_PEREMPTION_REQUETE + 40)
    assert not w.stubs[0].recus
    assert w.rav.etat in ("EN_ATTENTE", "RETOUR_LAC", "REMPLISSAGE") and w.rav.cible_camion is None
    print("[OK] Demande périmée : le Ravitailleur abandonne la course")


def test_camion_reel():
    """Intégration : un VRAI camion à sec reprend l'intervention après le transfert."""
    w = Monde()
    camion = Camion("Camion_1", 9, 10, 30, w.env.base_centre, w.bus)
    camion.eau = 25.0
    cell = (10, 10)
    w.env.feu_intensite[cell[1], cell[0]] = 100.0
    w.bus.envoyer({"performative": "ACCEPT-PROPOSAL", "sender": "Chef_1",
                   "receiver": camion.id,
                   "content": {"foyer": "F1", "centre": cell,
                               "cases": [cell], "bord": [cell]}})
    etats = []
    for _ in range(60):
        w.tick += 1
        for m in camion.etape(w.env):
            w.bus.envoyer(m)
        for m in w.rav.etape(w.env):
            w.bus.envoyer(m)
        etats.append(camion.etat)
        assert camion.eau >= 0.0
        if camion.etat == "DISPONIBLE" and w.env.feu_intensite[cell[1], cell[0]] == 0:
            break
    seq = [e for i, e in enumerate(etats) if i == 0 or e != etats[i - 1]]
    assert "DEMANDE_EAU" in seq, seq
    i = seq.index("DEMANDE_EAU")
    assert seq[i + 1] == "INTERVENTION", f"le transfert doit relancer l'intervention : {seq}"
    assert "RECHARGE" not in seq, "le camion a dû rentrer à la base : ravitailleur trop lent"
    assert w.env.feu_intensite[cell[1], cell[0]] == 0.0 and camion.etat == "DISPONIBLE"
    assert w.rav.nb_livraisons == 1
    print(f"[OK] Vrai camion : {' > '.join(seq)} (feu éteint grâce au transfert)")


def test_boucle_complete():
    """Chef + 3 camions à court d'eau + Ravitailleur : tous les feux éteints.
    Feu figé (pas de propagation) : on teste le circuit d'eau, pas la capacité
    de l'essaim face à un incendie qui s'étend (cf. test_essaim_realiste)."""
    w = Monde(dynamique=False)
    chef = ChefUnite("Chef_1", w.bus)
    evalu = EvaluateurStub(w.bus)
    # Hors de la base (3x3 au centre) : un camion DISPONIBLE sur la base se
    # remplit tout seul, il ne tomberait jamais à sec.
    camions = [Camion(f"Camion_{i + 1}", x, y, 30, w.env.base_centre, w.bus)
               for i, (x, y) in enumerate([(13, 13), (13, 17), (17, 13)])]
    for c in camions:
        c.eau = 60.0                           # juste au-dessus du seuil de repli
    zones = [(6, 6), (24, 6), (15, 25)]
    foyers = {}
    for x, y in zones:
        cases = [(x, y), (x, y + 1)]           # 2 cases : le camion tombe à sec
        for cx, cy in cases:
            w.env.feu_intensite[cy, cx] = 100.0
        foyers[(x, y)] = {"score": 100, "type": "FORET",
                          "cases": cases, "bord": cases}
    eteintes, etats_rav = set(), set()
    for _ in range(400):
        w.tick += 1
        evalu.publier(foyers, w.tick)
        agents = [chef.etape()] + [c.etape(w.env) for c in camions] + [w.rav.etape(w.env)]
        for msgs in agents:
            for m in msgs:
                if m["performative"] == "INFORM" and m["content"].get("type") == "feu_eteint":
                    eteintes.update(tuple(c) for c in m["content"].get("cells", []))
                w.bus.envoyer(m)
        etats_rav.add(w.rav.etat)
        assert all(c.eau >= 0 for c in camions)
        if set(zones) <= eteintes and not (w.env.feu_intensite > 0).any():
            break
    assert set(zones) <= eteintes, f"zones non traitées : {set(zones) - eteintes}"
    assert w.rav.nb_livraisons >= 2, f"{w.rav.nb_livraisons} livraisons seulement"
    assert not (w.env.feu_intensite > 0).any(), "il reste du feu"
    print(f"[OK] Boucle complète : feux éteints au tick {w.tick}, "
          f"{w.rav.nb_livraisons} livraisons ({w.rav.eau_livree:.0f} d'eau), "
          f"états du ravitailleur : {sorted(etats_rav)}")


if __name__ == "__main__":
    test_requete_mise_en_route()
    test_transfert_et_retour_lac()
    test_remplit_avant_de_partir()
    test_plus_proche_en_premier()
    test_reserve_basse_lac_puis_reprise()
    test_pas_de_doublon()
    test_camion_parti_abandon()
    test_camion_reel()
    test_boucle_complete()
    print("\nTous les tests du Ravitailleur sont passés.")
