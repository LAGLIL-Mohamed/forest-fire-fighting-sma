"""Tableau de comparaison commun (règles vs variante), apparié par seed.

Sous-groupe « difficiles » : parties de difficulté « Difficile » du scénario. Ce critère ne dépend pas du
résultat (l'ancienne colonne « 20 % pires » choisissait les pires parties des règles, ce qui biaise
mécaniquement l'écart en faveur de la variante : régression vers la moyenne).
"""
import numpy as np

from rl import episode


def _se(v):
    return v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")


def afficher(res, nom, seeds, alea):
    """res : {"règles": (n, 3), nom: (n, 3)} colonnes coût, maisons perdues, cases brûlées."""
    base, r = res["règles"], res[nom]
    dur = np.array([episode.tirer_scenario(s, alea)["difficulte"] == "Difficile" for s in seeds])
    print(f"\n{len(seeds)} seeds {seeds[0]}..{seeds[-1]} | écart = {nom} - règles "
          f"(négatif = mieux), apparié par seed\n")
    print(f"{'':20s}{'coût moy':>9s}{'écart coût':>15s}{'difficiles':>15s}{'maisons':>8s}"
          f"{'écart maisons':>15s}{'brûlées':>8s}{'catastr.':>10s}")
    cb = 100.0 * float((base[:, 1] >= 20).mean())
    print(f"{'règles':20s}{base[:, 0].mean():9.1f}{'-':>15s}{'-':>15s}{base[:, 1].mean():8.2f}"
          f"{'-':>15s}{base[:, 2].mean():8.1f}{cb:9.1f}%")
    d = r[:, 0] - base[:, 0]
    dm = r[:, 1] - base[:, 1]
    dd = d[dur]
    cv = 100.0 * float((r[:, 1] >= 20).mean())
    print(f"{nom:20s}{r[:, 0].mean():9.1f}{f'{d.mean():+.1f} ± {_se(d):.1f}':>15s}"
          f"{f'{dd.mean():+.1f} ± {_se(dd):.1f}':>15s}{r[:, 1].mean():8.2f}"
          f"{f'{dm.mean():+.2f} ± {_se(dm):.2f}':>15s}{r[:, 2].mean():8.1f}{cv:9.1f}%")
    print(f"(difficiles : {int(dur.sum())} parties)")
    print("\nLecture : si |écart| < 2 x erreur-type, la différence n'est pas démontrée.")
