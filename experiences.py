"""Usage : python experiences.py [ticks] [nb_seeds]  ->  resultats.csv"""
import csv
import statistics
import sys

from simulation import Simulation

EQUIPES = {
    "base":      {"drones": 4, "camions": 3, "ravitailleurs": 1},
    "renforcee": {"drones": 6, "camions": 5, "ravitailleurs": 2},
}
DIFFICULTES = ["Normal", "Difficile"]
SCENARIOS = ["Un foyer", "3 foyers", "Près maisons"]
METRIQUES = ["cases_brulees", "surface_sauvee_pct", "maisons_restantes",
             "delai_detection", "delai_reaction", "occupation_camions",
             "eau_consommee", "eau_livree", "messages_par_tick",
             "temps_intervention", "distance_camions", "cases_eteintes"]


def main(ticks=400, nb_seeds=5):
    lignes = []
    for (nom_eq, eq) in EQUIPES.items():
        for diff in DIFFICULTES:
            for scen in SCENARIOS:
                runs = []
                for seed in range(nb_seeds):
                    sim = Simulation(equipe=eq, scenario=scen, difficulte=diff, seed=seed)
                    sim.run(ticks)
                    runs.append(sim.stats())
                ligne = {"equipe": nom_eq, "difficulte": diff, "scenario": scen,
                         "seeds": nb_seeds, "ticks": ticks}
                for m in METRIQUES:
                    vals = [r[m] for r in runs if r[m] is not None]
                    ligne[m + "_moy"] = round(statistics.mean(vals), 2) if vals else ""
                    ligne[m + "_std"] = round(statistics.pstdev(vals), 2) if len(vals) > 1 else ""
                lignes.append(ligne)
                print(nom_eq, diff, scen, "ok")
    with open("resultats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 400, int(a[1]) if len(a) > 1 else 5)