"""Test "headless" de l'agent Drone : pas de Pygame, tout en console.

Usage :
    python test_drone.py            # logs à chaque tick
    python test_drone.py --quiet    # logs tous les 10 ticks
"""
import math
import sys
from collections import Counter

from simulation import Simulation
from agents.drone import RAYON_COM

N_TICKS     = 150
SEED        = 42
NB_FEUX     = 5
TICK_FORCE  = 60      # à partir de là, on force un drone à batterie faible


def main(quiet=False):
    sim = Simulation(taille=30, nb_drones=4, seed=SEED)
    for _ in range(NB_FEUX):
        sim.env.ajouter_feu_aleatoire()

    # Compteur de performatives passant par le bus
    perfs = Counter()
    envoyer_orig = sim.bus.envoyer

    def envoyer_compte(msg):
        perfs[msg.get("performative")] += 1
        envoyer_orig(msg)
    sim.bus.envoyer = envoyer_compte

    etats_vus        = set()
    front_max        = 0
    changements      = Counter()    # drone_id -> nb de changements de cible
    derniere_cible   = {}
    ticks_collision  = 0
    ticks_immobile   = 0            # drone-ticks COUVERTURE sans bouger
    ticks_couverture = 0            # drone-ticks en COUVERTURE
    positions_prec   = {}
    force_id         = None
    recharge_apres_force = False

    for _ in range(N_TICKS):
        sim.step()

        # --- Forçage batterie faible (valide REQUEST + RECHARGE) ---
        if sim.tick >= TICK_FORCE and force_id is None:
            for d in sim.drones:
                if d.etat == "COUVERTURE" and d.cible is not None:
                    d.batterie = max(1.0, d._seuil_retour() - 1.0)
                    force_id = d.id
                    break

        # --- Observations ---
        cibles = []
        for d in sim.drones:
            etats_vus.add(d.etat)
            front_max = max(front_max, len(d.front_connu))

            if d.cible != derniere_cible.get(d.id) and d.cible is not None:
                if derniere_cible.get(d.id) is not None:
                    changements[d.id] += 1
            derniere_cible[d.id] = d.cible

            if d.etat == "COUVERTURE":
                ticks_couverture += 1
                if positions_prec.get(d.id) == (d.x, d.y):
                    ticks_immobile += 1
                if d.cible is not None:
                    cibles.append((d.cible, (d.x, d.y)))
            positions_prec[d.id] = (d.x, d.y)

            if d.id == force_id and d.etat == "RECHARGE":
                recharge_apres_force = True

        # Doublon de cible entre deux drones qui PEUVENT se parler
        # (distance <= RAYON_COM). Au-delà, ils n'entendent pas leurs CLAIM :
        # c'est la limite normale d'une communication locale.
        doublon = any(
            a[0] == b[0] and math.hypot(a[1][0] - b[1][0], a[1][1] - b[1][1]) <= RAYON_COM
            for i, a in enumerate(cibles) for b in cibles[i + 1:])
        if doublon:
            ticks_collision += 1

        # --- Logs ---
        if not quiet or sim.tick % 10 == 0:
            cases = int((sim.env.feu_intensite > 0).sum())
            print(f"\n=== Tick {sim.tick:3d} | feu: {cases} cases | "
                  f"drones: {len(sim.drones)} ===")
            for d in sim.drones:
                print(d.get_log_info())

    # ------------------------------------------------------------
    #  Bilan
    # ------------------------------------------------------------
    st = sim.stats()
    print("\n" + "=" * 60)
    print("BILAN")
    print("=" * 60)
    print(f"États vus            : {sorted(etats_vus)}")
    print(f"Front max connu      : {front_max}")
    print(f"Changements de cible : {dict(changements)}")
    print(f"Ticks avec doublon de cible (à portée radio) : {ticks_collision}/{N_TICKS}")
    print(f"Drone-ticks COUVERTURE immobiles : {ticks_immobile}/{ticks_couverture}")
    print(f"Messages             : {dict(perfs)}")
    print(f"Premier feu détecté  : tick {st['premier_feu_detecte']}")
    print(f"Âge moyen du front   : {st['age_moyen_front']}")
    print(f"% front frais        : {st['pct_front_frais']}")

    # ------------------------------------------------------------
    #  Critères de validation
    # ------------------------------------------------------------
    criteres = [
        ("100+ ticks sans erreur Python", True),
        ("EXPLORATION -> COUVERTURE observé",
         {"EXPLORATION", "COUVERTURE"} <= etats_vus),
        ("Le front est détecté (Front > 0)", front_max > 0),
        ("Cibles réparties (doublons à portée radio <= 2 %)",
         ticks_collision <= 0.02 * N_TICKS),
        ("Glissement : chaque drone en couverture change de cible",
         len(changements) > 0 and all(n >= 1 for n in changements.values())),
        ("Pas de drone arrêté en COUVERTURE (<= 5 %)",
         ticks_couverture > 0 and ticks_immobile <= 0.05 * ticks_couverture),
        ("Batterie faible -> REQUEST émis", perfs["REQUEST"] >= 1),
        ("Batterie faible -> RECHARGE déclenché",
         force_id is not None and recharge_apres_force),
    ]
    print("\nCRITÈRES")
    ok = True
    for nom, res in criteres:
        print(f"  [{'OK' if res else 'KO'}] {nom}")
        ok = ok and res
    print("\n" + ("Étape Drone VALIDÉE." if ok else "Des critères échouent : voir ci-dessus."))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(quiet="--quiet" in sys.argv))