"""À lancer EN PREMIER : python -m rl.benchmark"""
import os
os.environ.setdefault("PYTHONHASHSEED", "0")
import time
from multiprocessing import cpu_count

from rl import episode
from rl.politiques import PolitiqueDrone

PROC = max(1, min(4, cpu_count() - 1))


def main():
    print(f"Cœurs logiques détectés : {cpu_count()} (processus utilisés : {PROC})\n")

    print("1) Équivalence : règles d'origine contre politique par défaut (doivent être identiques)")
    a = episode.jouer(None, 1)
    b = episode.jouer(PolitiqueDrone.defaut(), 1)
    ok = all(abs(a[k] - b[k]) < 1e-9 for k in a)
    print("   OK" if ok else f"   ECART -> à regarder :\n   {a}\n   {b}")

    print("\n2) Vitesse et sanité")
    durees, res = [], []
    for s in (11, 12, 13):
        t = time.time()
        r = episode.jouer(None, s)
        dt = time.time() - t
        durees.append(dt)
        res.append(r)
        print(f"   seed {s} : {dt:.1f}s, {r['ticks']:.0f} ticks ({r['ticks'] / dt:.0f}/s), "
              f"coût {r['cout']:.1f}, cases éteintes par les camions : {r['eteintes']:.0f}")
    moy = sum(durees) / len(durees)
    print(f"   durée moyenne d'une partie : {moy:.1f}s")
    for paires, seeds in ((8, 3), (12, 4)):
        n = 2 * paires * seeds
        print(f"   --paires {paires} --seeds {seeds} : {n} parties/génération "
              f"~ {n * moy / PROC:.0f}s par génération avec {PROC} processus")
    if all(r["eteintes"] == 0 for r in res):
        print("\nATTENTION : les camions n'ont rien éteint. Vérifie que le Chef correspond bien "
              "aux Camions/Évaluateur (foyers). Sinon l'entraînement n'optimise que la détection.")


if __name__ == "__main__":
    main()