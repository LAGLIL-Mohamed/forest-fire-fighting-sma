"""Compare les règles d'origine et des politiques apprises sur des seeds jamais vues.

python -m rl.evaluer --politique equipe=+rl/modeles/equipe.npz --seeds 100
python -m rl.evaluer --politique tout=rl/modeles/tout_drone.npz+rl/modeles/tout_equipe.npz --seeds 100
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONHASHSEED", "0")

import argparse
import csv
from multiprocessing import Pool, cpu_count

import numpy as np

from rl import episode
from rl.politiques import PolitiqueDrone
from rl.equipe import ParamsEquipe

METRIQUES = ["cout", "cases_brulees", "maisons_perdues", "delai_det",
             "ignorance", "crashs", "eteintes"]
_MOD, _MT, _AE = {}, episode.MAX_TICKS, False


def _init(specs, max_ticks, alea):
    global _MT, _AE
    _MT, _AE = max_ticks, alea
    for nom, (d, e) in specs.items():
        _MOD[nom] = (PolitiqueDrone.charger(d) if d else None,
                     ParamsEquipe.charger(e) if e else ParamsEquipe())


def _run(arg):
    nom, seed = arg
    pol, params = _MOD[nom]
    params.appliquer()
    return nom, seed, episode.jouer(pol, seed, _MT, _AE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--politique", action="append", default=[],
                    help="nom=drone.npz+equipe.npz (chaque partie est optionnelle)")
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--max-ticks", type=int, default=episode.MAX_TICKS)
    ap.add_argument("--processus", type=int, default=max(1, min(4, cpu_count() - 1)))
    ap.add_argument("--equipe-alea", action="store_true")
    ap.add_argument("--csv", default="rl/modeles/comparaison.csv")
    a = ap.parse_args()

    specs = {"regles": (None, None)}
    for p in a.politique:
        nom, _, ch = p.partition("=")
        d, _, e = ch.partition("+")
        specs[nom] = (d or None, e or None)
    seeds = list(range(1_000_000, 1_000_000 + a.seeds))
    taches = [(n, s) for n in specs for s in seeds]

    with Pool(a.processus, initializer=_init, initargs=(specs, a.max_ticks, a.equipe_alea)) as pool:
        res = pool.map(_run, taches, chunksize=1)

    par = {n: {} for n in specs}
    for nom, seed, r in res:
        par[nom][seed] = r

    print(f"\n{a.seeds} parties par politique (seeds jamais vues à l'entraînement)\n")
    print(f"{'politique':12s}" + "".join(f"{m:>17s}" for m in METRIQUES))
    for nom in specs:
        ligne = f"{nom:12s}"
        for m in METRIQUES:
            x = np.array([par[nom][s][m] for s in seeds])
            ligne += f"{x.mean():9.2f}±{x.std():5.2f}  "
        print(ligne)

    print("\nComparaison appariée du coût contre 'regles' (négatif = mieux que les règles)")
    base = np.array([par["regles"][s]["cout"] for s in seeds])
    for nom in specs:
        if nom == "regles":
            continue
        d = np.array([par[nom][s]["cout"] for s in seeds]) - base
        ic = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        verdict = ("meilleur" if d.mean() + ic < 0 else
                   "pire" if d.mean() - ic > 0 else "pas de différence démontrée")
        print(f"  {nom:12s} diff moyenne {d.mean():+8.2f}  IC95% ±{ic:.2f}  "
              f"meilleur dans {100 * (d < 0).mean():.0f}% des parties  -> {verdict}")

    os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["politique", "seed"] + METRIQUES)
        for nom in specs:
            for s in seeds:
                w.writerow([nom, s] + [par[nom][s][m] for m in METRIQUES])
    print(f"\nDétails : {a.csv}")


if __name__ == "__main__":
    main()