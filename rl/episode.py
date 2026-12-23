"""Une partie sans affichage. Le scénario dépend de la seed. Score = coût (plus bas = mieux)."""
import numpy as np

import config as C
from simulation import Simulation

MAX_TICKS    = 300
CALME_REQUIS = 20          # ticks sans feu avant de déclarer la partie finie

# Pondérations du coût : à ajuster selon ce que tu veux privilégier
POIDS_COUT = {
    "maison": 8.0,            # par maison perdue
    "integrale_feu": 0.01,    # par case en feu et par tick
    "ignorance": 25.0,        # x (1 - part des cases en feu connues d'au moins un drone)
    "crash": 5.0,             # par drone crashé
    "detection": 0.05,        # par tick avant la première détection
}


def tirer_scenario(seed, alea_equipe=False):
    rng = np.random.default_rng(seed + 7919)
    T = C.TAILLE
    foyers = [(int(rng.integers(2, T - 4)), int(rng.integers(2, T - 4)), int(rng.integers(2, 4)))
              for _ in range(int(rng.integers(1, 4)))]
    equipe = dict(C.EQUIPE_INITIALE)
    if alea_equipe:
        equipe = {"drones": int(rng.integers(2, 7)), "camions": int(rng.integers(2, 5)),
                  "ravitailleurs": int(rng.integers(1, 3))}
    return {
        "foyers": foyers,
        "difficulte": ["Facile", "Normal", "Difficile"][int(rng.integers(0, 3))],
        "vent": "NSEO"[int(rng.integers(0, 4))],
        "departs_tardifs": [int(rng.integers(40, 160))] if rng.random() < 0.5 else [],
        "equipe": equipe,
    }


def jouer(politique, seed, max_ticks=MAX_TICKS, alea_equipe=False, politique_camion=None,
          predicteur_eval=None, fusion_eval="max", cerveau_eval=None,
          politique_chef=None, politique_ravitailleur=None):
    sc = tirer_scenario(seed, alea_equipe)
    C.SCENARIOS["_train"] = sc["foyers"]
    sim = Simulation(equipe=sc["equipe"], scenario="_train", difficulte=sc["difficulte"],
                     seed=seed, politique_drone=politique,
                     politique_camion=politique_camion,
                     predicteur_eval=predicteur_eval, fusion_eval=fusion_eval,
                     cerveau_eval=cerveau_eval, politique_chef=politique_chef,
                     politique_ravitailleur=politique_ravitailleur)
    sim.feux_auto_periode = 0
    sim.definir_vent(sc["vent"])
    env = sim.env
    if env.feu_intensite.sum() == 0:
        env.ajouter_foyer(10, 10, 3)

    departs = sorted(sc["departs_tardifs"])
    integrale, calme, t_det = 0.0, 0, None
    attente_eau = 0
    conn_somme, conn_n = 0.0, 0
    t = 0
    for t in range(1, max_ticks + 1):
        if departs and t == departs[0]:
            departs.pop(0)
            env.ajouter_feu_aleatoire()
        sim.step()
        attente_eau += sum(1 for c in sim.camions if c.etat == "DEMANDE_EAU")
        brule = env.feu_intensite > 0
        n = int(brule.sum())
        integrale += n
        if n:
            calme = 0
            connu = np.zeros_like(brule)
            for d in sim.drones:
                connu |= d.carte.feu_connu > 0
            conn = float((connu & brule).sum()) / n
            conn_somme += conn
            conn_n += 1
            if t_det is None and conn > 0:
                t_det = t
        else:
            calme += 1
            if calme >= CALME_REQUIS and not departs:
                break

    s = sim.stats()
    dep = [d for r in sim.ravitailleurs for d in r.departs_lac]
    perdues = s["maisons_initiales"] - s["maisons_restantes"]
    ignorance = 1.0 - (conn_somme / conn_n if conn_n else 1.0)
    delai = t_det if t_det is not None else max_ticks
    W = POIDS_COUT
    cout = (s["cases_brulees"] + s["feu_cases"] + W["maison"] * perdues
            + W["integrale_feu"] * integrale + W["ignorance"] * ignorance
            + W["crash"] * s["drones_crashes"] + W["detection"] * delai)
    eau_utile = sum(c.eau_utile for c in sim.camions)
    eau_perdue = sum(c.eau_perdue for c in sim.camions)
    return {"cout": float(cout), "cases_brulees": float(s["cases_brulees"]),
            "maisons_perdues": float(perdues), "delai_det": float(delai),
            "ignorance": float(ignorance), "crashs": float(s["drones_crashes"]),
            "eteintes": float(s["cases_eteintes"]), "ticks": float(t),
            "eau_livree": float(s["eau_livree"]), "eau_utile": float(eau_utile),
            "eau_perdue": float(eau_perdue), "attente_eau": float(attente_eau),
            "eau_depart_lac": float(np.mean(dep)) if dep else 0.0}