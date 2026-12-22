"""Banc d'essai "headless" du Chef d'unité (Contract Net).

Le Chef et les Camions sont les VRAIS agents. Seul l'Évaluateur, pas encore
écrit, est simulé par un stub qui publie la liste des zones prioritaires.

Usage :  python test_chef.py
"""
import random

import numpy as np

from environnement import EnvironnementIntelligent
from message_bus import MessageBus
from agents.camion import Camion
from agents.chef_unite import (ChefUnite, DELAI_COLLECTE_OFFRES,
                               MAX_ABANDONS_ZONE, PERIODE_RELANCE)

BASE = ((15, 15), (14, 15), (16, 15))


class EvaluateurStub:
    id = "Evaluateur_1"

    def __init__(self, bus):
        self.bus = bus
        bus.enregistrer_agent(self.id)

    def publier(self, zones, tick):
        foyers = []
        for cell, info in zones.items():
            cell = tuple(cell)
            score = float(info.get("score", 10))
            cases = [tuple(c) for c in info.get("cases", [cell])]
            foyers.append({
                "id": f"F_{cell[0]}_{cell[1]}", "centre": cell,
                "taille": len(cases), "intensite": score, "score": score,
                "type": info.get("type", "FORET"),
                "cases": cases, "bord": [tuple(c) for c in info.get("bord", cases)],
                "besoin": info.get("besoin", 1),
                "risque": 0.0, "croissance": 0.0, "confiance": 1.0,
                "maison": None})
        self.bus.envoyer({"performative": "INFORM", "sender": self.id,
                          "receiver": "Chef_1", "timestamp": tick,
                          "content": {"type": "priorites", "foyers": foyers}})

    @staticmethod
    def depuis_env(env, nb=10):
        """Les nb cases en feu les plus intenses (maison : score 100)."""
        ys, xs = np.nonzero(env.feu_intensite > 0)
        cells = sorted(zip(xs.tolist(), ys.tolist()),
                       key=lambda c: (-env.feu_intensite[c[1], c[0]], c))[:nb]
        return {c: {"score": 100 if env.type_terrain[c[1], c[0]] == 2
                    else max(10, int(env.feu_intensite[c[1], c[0]])),
                    "type": "MAISON" if env.type_terrain[c[1], c[0]] == 2
                    else "FORET"} for c in cells}


class Monde:
    def __init__(self, positions=BASE, seed=1, auto_eval=False):
        random.seed(seed)
        np.random.seed(seed)
        self.env = EnvironnementIntelligent(30)
        self.env.feu_intensite[:] = 0.0
        self.bus = MessageBus()
        self.chef = ChefUnite("Chef_1", self.bus)
        self.evaluateur = EvaluateurStub(self.bus)
        self.camions = [Camion(f"Camion_{i + 1}", x, y, 30,
                               self.env.base_centre, self.bus)
                        for i, (x, y) in enumerate(positions)]
        self.tick = 0
        self.auto_eval = auto_eval
        self.log = []          # (tick, message)
        self.cfp_log = []      # (tick, cell, zone_deja_assignee)

    def envoyer(self, m):
        self.log.append((self.tick, m))
        if m["performative"] == "CFP":
            cell = m["content"]["cell"]
            self.cfp_log.append((self.tick, cell, cell in self.chef.agents_assignes))
        self.bus.envoyer(m)

    def step(self, hook=None):
        self.tick += 1
        if self.tick % 3 == 0:
            self.env.mettre_a_jour()
        if hook:
            hook(self)
        if self.auto_eval:
            self.evaluateur.publier(EvaluateurStub.depuis_env(self.env), self.tick)
        for m in self.chef.etape():
            self.envoyer(m)
        for c in self.camions:
            for m in c.etape(self.env):
                self.envoyer(m)
        ag = list(self.chef.agents_assignes.values())
        assert len(ag) == len(set(ag)), f"agent assigné à 2 zones : {self.chef.agents_assignes}"

    def run(self, n, hook=None):
        for _ in range(n):
            self.step(hook)

    def msgs(self, perf, **content):
        return [(t, m) for t, m in self.log if m["performative"] == perf
                and all(m["content"].get(k) == v for k, v in content.items())]


# ---------------------------------------------------------------------
def test_priorites_vers_cfp():
    """Le Chef reçoit les priorités et émet un CFP broadcast par zone éligible
    (scores sous le seuil exclus)."""
    w = Monde()
    w.evaluateur.publier({
        (10, 10): {"score": 100, "type": "MAISON"},
        (12, 3):  {"score": 50,  "type": "FORET"},
        (5, 5):   {"score": 50,  "type": "MAISON"},   # < 100 : maison non critique
        (20, 20): {"score": 5,   "type": "FORET"},    # < 10  : 1 case isolée
    }, w.tick)
    w.step()
    cfps = w.msgs("CFP")
    assert {m["content"]["cell"] for _, m in cfps} == {(10, 10), (12, 3)}, cfps
    assert all(m["receiver"] == "broadcast" for _, m in cfps)
    print("[OK] Priorités -> CFP broadcast (zones sous le seuil ignorées)")


def test_attribution_plus_proche():
    """Après le délai de collecte : ACCEPT au plus proche, REJECT aux autres."""
    w = Monde(positions=[(15, 15), (12, 12), (25, 25)])
    cell = (10, 10)
    w.env.feu_intensite[cell[1], cell[0]] = 30.0
    w.evaluateur.publier({cell: {"score": 100, "type": "MAISON"}}, w.tick)
    for _ in range(DELAI_COLLECTE_OFFRES + 5):
        w.step()
        if w.chef.agents_assignes:
            break
    assert w.chef.agents_assignes, "aucune attribution"
    acc = w.msgs("ACCEPT-PROPOSAL")
    rej = w.msgs("REJECT-PROPOSAL")
    assert len(acc) == 1 and acc[0][1]["receiver"] == "Camion_2", acc
    assert {m["receiver"] for _, m in rej} == {"Camion_1", "Camion_3"}, rej
    assert not w.chef.missions_actives
    assert w.chef.agents_assignes == {cell: "Camion_2"}
    assert w.camions[1].etat == "EN_ROUTE" and w.camions[1].cible == cell
    print("[OK] Contract Net : Camion_2 (le plus proche) reçoit ACCEPT, les 2 autres REJECT")


def test_relance_apres_inatteignable():
    """REFUSE 'Inatteignable' -> nouveau CFP pour la même zone, sans l'agent
    qui a abandonné ; après MAX_ABANDONS_ZONE abandons, quarantaine."""
    w = Monde()
    cell = (7, 22)                                   # milieu du lac

    def feu_et_priorite(m):
        m.env.feu_intensite[cell[1], cell[0]] = 100.0
        m.evaluateur.publier({cell: {"score": 100, "type": "MAISON"}}, m.tick)
    w.run(110, feu_et_priorite)

    refus = w.msgs("REFUSE", raison="Inatteignable")
    assert len(refus) == MAX_ABANDONS_ZONE, f"{len(refus)} abandons"
    agents = [m["sender"] for _, m in refus]
    assert len(set(agents)) == MAX_ABANDONS_ZONE, \
        f"le même agent a retenté la zone : {agents}"
    t_refus = refus[0][0]
    relances = [t for t, c, _ in w.cfp_log if c == cell and t > t_refus]
    assert relances and relances[0] <= t_refus + 1, \
        f"pas de relance immédiate (refus t={t_refus}, CFP {relances[:2]})"
    assert w.chef.nb_cfp[cell] == MAX_ABANDONS_ZONE, \
        f"CFP émis : {w.chef.nb_cfp[cell]} (attendu {MAX_ABANDONS_ZONE}, puis quarantaine)"
    print(f"[OK] Relance après 'Inatteignable' (CFP au tick {relances[0]}), "
          f"3 agents distincts, puis quarantaine : pas de boucle infinie")


def test_pas_de_spam_cfp():
    """Pas de CFP sur une zone déjà assignée ou déjà en cours d'appel d'offres."""
    w = Monde(auto_eval=True)
    w.env.feu_intensite[10, 10] = 30.0
    w.run(45)
    assert w.chef.nb_cfp[(10, 10)] == 1, f"{w.chef.nb_cfp[(10, 10)]} CFP"
    assert all(not assignee for _, _, assignee in w.cfp_log), \
        "CFP émis pour une zone déjà assignée"
    print("[OK] Un seul CFP par zone (aucun envoi pendant appel d'offres ou assignation)")


def test_sans_offre_relance_espacee():
    """Aucun agent disponible : la zone est retirée, puis relancée à cadence
    limitée (PERIODE_RELANCE), pas à chaque tick."""
    w = Monde(positions=[])
    w.evaluateur.publier({(10, 10): {"score": 100, "type": "MAISON"}}, w.tick)
    w.run(DELAI_COLLECTE_OFFRES + 1)
    assert not w.chef.missions_actives and not w.chef.agents_assignes
    w.run(12)

    def fixe(m):
        m.evaluateur.publier({(10, 10): {"score": 100, "type": "MAISON"}}, m.tick)
    w2 = Monde(positions=[])
    w2.run(12, fixe)
    ticks = [t for t, c, _ in w2.cfp_log]
    assert ticks == [1, 1 + PERIODE_RELANCE, 1 + 2 * PERIODE_RELANCE], ticks
    print(f"[OK] Sans offre : relance espacée (CFP aux ticks {ticks})")


def test_zone_disparue_annule_cfp():
    """L'Évaluateur retire la zone avant l'attribution : CFP annulé, REJECT
    aux candidats, aucune mission pour rien."""
    w = Monde()
    w.evaluateur.publier({(10, 10): {"score": 100, "type": "MAISON"}}, w.tick)
    w.step()
    w.evaluateur.publier({}, w.tick)
    w.run(5)
    assert not w.msgs("ACCEPT-PROPOSAL")
    assert len(w.msgs("REJECT-PROPOSAL")) == 3
    assert not w.chef.missions_actives and not w.chef.agents_assignes
    print("[OK] Zone disparue : CFP annulé, aucun camion envoyé pour rien")


def test_boucle_complete():
    """Évaluateur -> Chef -> Camions : plusieurs feux, tous traités, jamais
    deux zones pour un même agent."""
    w = Monde(auto_eval=True)
    zones = [(6, 6), (24, 6), (15, 25)]
    for x, y in zones:
        w.env.feu_intensite[y, x] = 30.0
    w.run(150)
    eteintes = {tuple(m["content"]["cell"])
                for _, m in w.msgs("INFORM", type="feu_eteint")}
    assert set(zones) <= eteintes, f"zones non traitées : {set(zones) - eteintes}"
    assert all(not a for _, _, a in w.cfp_log), "CFP sur zone déjà assignée"
    assert all(c.etat == "DISPONIBLE" for c in w.camions), \
        [(c.id, c.etat) for c in w.camions]
    print(f"[OK] Boucle complète : {len(zones)} feux éteints par 3 camions, "
          f"{sum(w.chef.nb_cfp.values())} CFP au total")


if __name__ == "__main__":
    test_priorites_vers_cfp()
    test_attribution_plus_proche()
    test_relance_apres_inatteignable()
    test_pas_de_spam_cfp()
    test_sans_offre_relance_espacee()
    test_zone_disparue_annule_cfp()
    test_boucle_complete()
    print("\nTous les tests du Chef d'unité sont passés.")
