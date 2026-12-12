"""Banc d'essai "headless" de l'agent Camion-pompier.

Le Chef d'unité et le Ravitailleur n'existent pas encore : ils sont simulés
ici par de simples stubs qui parlent le même protocole FIPA-ACL.

Usage :  python test_camion.py
"""
import random

import numpy as np

from environnement import EnvironnementIntelligent
from message_bus import MessageBus
from agents.camion import Camion, DELAI_ATTENTE_EAU, PATIENCE_BLOCAGE


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


class ChefStub:
    """Lance des CFP, attribue la mission au plus proche, garde un journal."""
    id = "Chef_1"

    def __init__(self, bus):
        self.bus = bus
        bus.enregistrer_agent(self.id)
        self.recus = []
        self.propositions = {}

    def cfp(self, cell, tick):
        self.bus.envoyer({"performative": "CFP", "sender": self.id,
                          "receiver": "broadcast",
                          "content": {"cell": cell}, "timestamp": tick})

    def lire(self):
        for m in self.bus.recevoir(self.id):
            self.recus.append(m)
            if m["performative"] == "PROPOSE":
                self.propositions.setdefault(m["content"]["cell"], []).append(m)

    def attribuer(self, cell, tick):
        props = sorted(self.propositions.pop(cell, []),
                       key=lambda m: m["content"]["distance"])
        if not props:
            return None
        gagnant = props[0]["sender"]
        for m in props:
            perf = "ACCEPT-PROPOSAL" if m["sender"] == gagnant else "REJECT-PROPOSAL"
            self.bus.envoyer({"performative": perf, "sender": self.id,
                              "receiver": m["sender"],
                              "content": {"cell": cell}, "timestamp": tick})
        return gagnant

    def accepter_direct(self, camion_id, cell, tick):
        self.bus.envoyer({"performative": "ACCEPT-PROPOSAL", "sender": self.id,
                          "receiver": camion_id,
                          "content": {"cell": cell}, "timestamp": tick})

    def compte(self, perf, raison=None, type_=None):
        n = 0
        for m in self.recus:
            if m["performative"] != perf:
                continue
            c = m.get("content", {})
            if raison is not None and c.get("raison") != raison:
                continue
            if type_ is not None and c.get("type") != type_:
                continue
            n += 1
        return n


class Monde:
    def __init__(self, positions=((15, 15), (14, 15), (16, 15)), seed=1):
        random.seed(seed)
        np.random.seed(seed)
        self.env = EnvironnementIntelligent(30)
        self.env.feu_intensite[:] = 0.0
        self.bus = MessageBus()
        self.chef = ChefStub(self.bus)
        self.camions = [Camion(f"Camion_{i + 1}", x, y, 30,
                               self.env.base_centre, self.bus)
                        for i, (x, y) in enumerate(positions)]
        self.tick = 0
        self.eau_min = 100.0

    def camion(self, cid):
        return next(c for c in self.camions if c.id == cid)

    def step(self, hook=None):
        self.tick += 1
        if self.tick % 3 == 0:
            self.env.mettre_a_jour()
        if hook:
            hook(self)
        for c in self.camions:
            for m in c.etape(self.env):
                self.bus.envoyer(m)
            self.eau_min = min(self.eau_min, c.eau)
            assert self.env.type_terrain[c.y, c.x] != 3, \
                f"{c.id} est dans l'eau en {(c.x, c.y)}"
        self.chef.lire()

    def run(self, n, hook=None):
        for _ in range(n):
            self.step(hook)


# ---------------------------------------------------------------------
def test_refus_cfp():
    """Refus motivés : pas d'eau, trop loin, occupé."""
    w = Monde(positions=[(15, 15), (0, 0), (14, 15)])
    w.camions[0].eau = 10.0                      # Pas d'eau
    w.chef.accepter_direct(w.camions[2].id, (20, 20), w.tick)       # Occupé
    w.step()
    assert w.camions[2].etat == "EN_ROUTE"
    w.chef.cfp((28, 28), w.tick)                 # (0,0) -> (28,28) : 28 >= 25
    w.step()
    for raison in ("Pas d'eau", "Trop loin", "Occupé"):
        assert w.chef.compte("REFUSE", raison=raison) == 1, \
            f"REFUSE '{raison}' manquant"
    assert w.chef.compte("PROPOSE") == 0
    print("[OK] CFP refusé avec la bonne raison (eau, distance, occupé)")


def test_mission_nominale():
    """CFP -> PROPOSE -> ACCEPT -> EN_ROUTE -> INTERVENTION -> feu éteint."""
    w = Monde()
    cell = (10, 10)
    w.env.feu_intensite[cell[1], cell[0]] = 60.0
    w.chef.cfp(cell, w.tick)
    w.step()
    assert w.chef.compte("PROPOSE") == 3, "les 3 camions doivent proposer"
    gagnant = w.chef.attribuer(cell, w.tick)
    c = w.camion(gagnant)
    d0 = cheb((c.x, c.y), cell)

    etats, intensites, distances = set(), [], []
    eteint = False
    for _ in range(60):
        w.step()
        etats.add(c.etat)
        distances.append(cheb((c.x, c.y), cell))
        if c.etat == "INTERVENTION":
            intensites.append(w.env.feu_intensite[cell[1], cell[0]])
        if intensites and w.env.feu_intensite[cell[1], cell[0]] == 0.0:
            eteint = True      # (la case peut se rallumer ensuite : physique du feu)

    assert "EN_ROUTE" in etats and "INTERVENTION" in etats, etats
    assert min(distances) <= 1 < d0, "le camion doit se rapprocher de la cible"
    assert len(intensites) >= 2 and intensites[-1] < intensites[0], \
        f"l'intensité doit baisser pendant l'intervention : {intensites}"
    assert eteint, "feu non éteint"
    assert c.etat == "DISPONIBLE" and c.cible is None
    assert w.chef.compte("INFORM", type_="feu_eteint") >= 1
    autres = [x for x in w.camions if x.id != gagnant]
    assert all(x.etat == "DISPONIBLE" and x.cible is None for x in autres), \
        "les perdants (REJECT-PROPOSAL) doivent rester disponibles"
    print(f"[OK] Mission nominale : {gagnant}, distance {d0} -> {min(distances)}, "
          f"intensité {intensites[0]:.0f} -> {intensites[-1]:.0f}, éteint")


def _lancer_mission_eau_courte(w):
    """Un camion à 25 d'eau face à un feu de 100 : il tombe à sec."""
    cell = (10, 10)
    c = w.camions[0]
    c.eau = 25.0
    w.env.feu_intensite[cell[1], cell[0]] = 100.0
    w.chef.cfp(cell, w.tick)
    w.step()
    assert w.chef.attribuer(cell, w.tick) == c.id
    return c, cell


def test_demande_eau_avec_ravitailleur():
    """Réservoir vide -> REQUEST ; le ravitaillement relance l'intervention."""
    w = Monde(positions=[(9, 10)])
    c, cell = _lancer_mission_eau_courte(w)
    for _ in range(30):
        w.step()
        if c.etat == "DEMANDE_EAU":
            break
    assert c.etat == "DEMANDE_EAU", f"état {c.etat}"
    assert c.eau == 0.0 and w.eau_min >= 0.0
    assert w.chef.compte("REQUEST", type_="eau") >= 1, "REQUEST eau manquant"

    # Le Ravitailleur (simulé) livre 60 d'eau
    w.bus.envoyer({"performative": "INFORM", "sender": "Ravitailleur_1",
                   "receiver": c.id, "timestamp": w.tick,
                   "content": {"type": "ravitaillement", "quantite": 60.0}})
    w.step()
    # il reprend l'arrosage dès le tick de réception : 60 - 10 = 50
    assert c.etat == "INTERVENTION" and c.eau >= 50.0, (c.etat, c.eau)
    w.run(30)
    # mission terminée (la case peut se rallumer ensuite : physique du feu)
    assert w.chef.compte("INFORM", type_="feu_eteint") >= 1 and c.etat == "DISPONIBLE"
    assert w.eau_min >= 0.0
    print("[OK] REQUEST eau émis à sec, reprise après ravitaillement, eau jamais < 0")


def test_demande_eau_sans_ravitailleur():
    """Personne ne répond : retour à la base, plein, puis retour au feu."""
    w = Monde(positions=[(9, 10)])
    c, cell = _lancer_mission_eau_courte(w)
    etats = set()
    for _ in range(DELAI_ATTENTE_EAU + 120):
        w.step()
        etats.add(c.etat)
        if c.etat == "DISPONIBLE":
            break
    assert "DEMANDE_EAU" in etats and "RECHARGE" in etats, etats
    assert c.etat == "DISPONIBLE", f"camion bloqué en {c.etat}"
    assert w.eau_min >= 0.0
    print("[OK] Sans ravitailleur : DEMANDE_EAU -> RECHARGE (base) -> mission terminée")


def test_cible_inatteignable():
    """Cible au milieu du lac : le camion abandonne, il ne reste pas EN_ROUTE."""
    w = Monde(positions=[(15, 15)])
    c = w.camions[0]
    cell = (7, 22)                                  # centre du lac (x 5-9, y 20-24)

    def maintenir_feu(m):
        m.env.feu_intensite[cell[1], cell[0]] = 100.0
    w.chef.accepter_direct(c.id, cell, w.tick)
    n_max = 40 + PATIENCE_BLOCAGE + 20
    for _ in range(n_max):
        w.step(maintenir_feu)
        if c.etat == "DISPONIBLE":
            break
    assert c.etat == "DISPONIBLE" and c.cible is None, \
        f"camion toujours {c.etat} après {n_max} ticks"
    assert w.chef.compte("REFUSE", raison="Inatteignable") == 1
    assert c.eau == 100.0, "aucun arrosage ne doit avoir eu lieu"
    print(f"[OK] Cible inatteignable abandonnée au tick {w.tick} (REFUSE 'Inatteignable')")


def test_cible_encerclee():
    """Cible entourée de flammes : arrêt à distance 2 et arrosage au jet."""
    w = Monde(positions=[(15, 15)])
    c = w.camions[0]
    cell = (10, 10)

    def anneau(m):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (dx, dy) != (0, 0):
                    m.env.feu_intensite[cell[1] + dy, cell[0] + dx] = 100.0
    w.env.feu_intensite[cell[1], cell[0]] = 100.0
    anneau(w)
    w.chef.accepter_direct(c.id, cell, w.tick)
    traversee = False
    for _ in range(80):
        w.step(anneau)
        if w.env.feu_intensite[c.y, c.x] > 0 and (c.x, c.y) != (15, 15):
            traversee = True
        if c.etat == "DISPONIBLE":
            break
    assert not traversee, "le camion a traversé le feu"
    assert w.env.feu_intensite[cell[1], cell[0]] == 0.0, "cible non éteinte au jet"
    assert c.etat == "DISPONIBLE"
    print("[OK] Cible encerclée : arrosage à distance 2, sans traverser le feu")


if __name__ == "__main__":
    test_refus_cfp()
    test_mission_nominale()
    test_demande_eau_avec_ravitailleur()
    test_demande_eau_sans_ravitailleur()
    test_cible_inatteignable()
    test_cible_encerclee()
    print("\nTous les tests du camion sont passés.")
