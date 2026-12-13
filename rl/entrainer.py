"""Entraînement par stratégie d'évolution, coût normalisé par seed.

  Équipe seule :   python -m rl.entrainer --cible equipe --sortie rl/modeles/equipe.npz
  Drones seuls :   python -m rl.entrainer --cible drones --mode lineaire --sortie rl/modeles/drones.npz
  Les deux :       python -m rl.entrainer --cible tout --sortie rl/modeles/tout.npz
                   (écrit tout_drone.npz et tout_equipe.npz)
À lancer depuis la racine du projet.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONHASHSEED", "0")

import argparse
import csv
import time
from multiprocessing import Pool, cpu_count

import numpy as np

from rl import episode
from rl.politiques import Espace
from rl.equipe import EspaceEquipe, ParamsEquipe

OFFSET = 100.0      # coût relatif = (coût - coût_règles) / (coût_règles + OFFSET)

_ED = _EE = None
_ND = _NE = 0
_MAX_TICKS, _ALEA = episode.MAX_TICKS, False


def _init(cfg):
    global _ED, _EE, _ND, _NE, _MAX_TICKS, _ALEA
    _ED = Espace(mlp=cfg["mlp"], explo=True, depart=cfg["depart"])
    _EE = EspaceEquipe(depart=cfg["depart_equipe"])
    _ND = _ED.dim if cfg["drones"] else 0
    _NE = _EE.dim if cfg["equipe"] else 0
    _MAX_TICKS, _ALEA = cfg["max_ticks"], cfg["alea_equipe"]


def _construire(z):
    pol = _ED.vers_politique(z[:_ND]) if _ND else _ED.ref
    params = _EE.vers_params(z[_ND:]) if _NE else _EE.ref
    return pol, params


def _base(seed):
    """Coût des règles d'origine sur cette seed."""
    ParamsEquipe().appliquer()
    return episode.jouer(None, seed, _MAX_TICKS, _ALEA)["cout"]


def _tache(arg):
    z, seed, base = arg
    pol, params = _construire(z)
    params.appliquer()
    c = episode.jouer(pol, seed, _MAX_TICKS, _ALEA)["cout"]
    return (c - base) / (base + OFFSET)


def rangs_centres(x):
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r / (len(x) - 1) - 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cible", choices=["equipe", "drones", "tout"], default="equipe")
    ap.add_argument("--mode", choices=["lineaire", "mlp"], default="lineaire", help="type de politique drone")
    ap.add_argument("--depart", default=None, help="politique drone .npz de départ")
    ap.add_argument("--depart-equipe", default=None, help="paramètres d'équipe .npz de départ")
    ap.add_argument("--sortie", default="rl/modeles/equipe.npz")
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--paires", type=int, default=6, help="paires de perturbations (population = 2x)")
    ap.add_argument("--seeds", type=int, default=8, help="parties par candidat et par génération")
    ap.add_argument("--pool-seeds", type=int, default=300, help="taille du pool de seeds d'entraînement")
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--ancrage", type=float, default=0.02)
    ap.add_argument("--max-ticks", type=int, default=episode.MAX_TICKS)
    ap.add_argument("--val-seeds", type=int, default=40)
    ap.add_argument("--val-periode", type=int, default=5)
    ap.add_argument("--marge", type=float, default=0.02, help="gain relatif minimal pour sauvegarder")
    ap.add_argument("--processus", type=int, default=max(1, min(4, cpu_count() - 1)))
    ap.add_argument("--budget-min", type=float, default=0.0)
    ap.add_argument("--equipe-alea", action="store_true")
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()

    cfg = dict(mlp=a.mode == "mlp", depart=a.depart, depart_equipe=a.depart_equipe,
               drones=a.cible in ("drones", "tout"), equipe=a.cible in ("equipe", "tout"),
               max_ticks=a.max_ticks, alea_equipe=a.equipe_alea)
    ed = Espace(mlp=cfg["mlp"], explo=True, depart=a.depart)
    ee = EspaceEquipe(depart=a.depart_equipe)
    nd = ed.dim if cfg["drones"] else 0
    ne = ee.dim if cfg["equipe"] else 0
    dim = nd + ne

    f_drone = a.sortie if a.cible == "drones" else a.sortie.replace(".npz", "_drone.npz")
    f_equipe = a.sortie if a.cible == "equipe" else a.sortie.replace(".npz", "_equipe.npz")

    def sauver(z):
        if nd:
            ed.vers_politique(z[:nd]).sauver(f_drone)
        if ne:
            ee.vers_params(z[nd:]).sauver(f_equipe)

    rng = np.random.default_rng(a.graine)
    z, m, v = np.zeros(dim), np.zeros(dim), np.zeros(dim)
    b1, b2 = 0.9, 0.999
    seeds_val = list(range(900_000, 900_000 + a.val_seeds))
    bases = {}

    os.makedirs(os.path.dirname(a.sortie) or ".", exist_ok=True)
    log = open(a.sortie.replace(".npz", "_log.csv"), "w", newline="")
    wr = csv.writer(log)
    wr.writerow(["gen", "delta_pop_moy", "delta_pop_min", "delta_val", "se_val", "secondes"])
    print(f"Cible : {a.cible} | paramètres : {dim} | processus : {a.processus} | "
          f"parties/génération : {2 * a.paires * a.seeds}")
    print("Coût relatif : négatif = mieux que les règles (-0.05 = 5 % mieux)")

    t0 = time.time()
    with Pool(a.processus, initializer=_init, initargs=(cfg,)) as pool:
        def besoin_bases(seeds):
            manque = [s for s in seeds if s not in bases]
            for s, b in zip(manque, pool.map(_base, manque)):
                bases[s] = b

        def val(zz):
            besoin_bases(seeds_val)
            d = np.array(pool.map(_tache, [(zz, s, bases[s]) for s in seeds_val], chunksize=1))
            return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))

        meilleur, se = val(z)
        sauver(z)
        print(f"Départ : validation {meilleur:+.3f} ± {se:.3f}")

        for g in range(1, a.generations + 1):
            tg = time.time()
            seeds = [int(s) for s in rng.choice(a.pool_seeds, a.seeds, replace=False)]
            besoin_bases(seeds)
            eps = rng.standard_normal((a.paires, dim))
            cands = np.concatenate([z + a.sigma * eps, z - a.sigma * eps])
            taches = [(c, s, bases[s]) for c in cands for s in seeds]
            d = np.array(pool.map(_tache, taches, chunksize=1)).reshape(len(cands), len(seeds))
            couts = d.mean(1)                            # delta relatif moyen par candidat
            F = rangs_centres(-couts)
            diff = F[:a.paires] - F[a.paires:]
            grad = (diff[:, None] * eps).sum(0) / (2 * a.paires * a.sigma) - a.ancrage * z
            m = b1 * m + (1 - b1) * grad
            v = b2 * v + (1 - b2) * grad ** 2
            z = z + a.lr * (m / (1 - b1 ** g)) / (np.sqrt(v / (1 - b2 ** g)) + 1e-8)

            cv, sev, marque = "", "", ""
            if g % a.val_periode == 0 or g == a.generations:
                cv, sev = val(z)
                if cv < meilleur - a.marge:
                    meilleur = cv
                    sauver(z)
                    marque = "  <- sauvegardé"
                marque = f" | validation {cv:+.3f} ± {sev:.3f} (meilleur {meilleur:+.3f}){marque}"
            print(f"gen {g:3d} | pop moy {couts.mean():+.3f} min {couts.min():+.3f}{marque} "
                  f"| {time.time() - tg:.0f}s")
            wr.writerow([g, couts.mean(), couts.min(), cv, sev, round(time.time() - tg, 1)])
            log.flush()
            if a.budget_min and (time.time() - t0) / 60 > a.budget_min:
                print("Budget de temps atteint, arrêt.")
                break
    log.close()
    print(f"Terminé. Meilleure validation : {meilleur:+.3f}")
    if ne:
        print("Paramètres d'équipe sauvegardés :", ParamsEquipe.charger(f_equipe))


if __name__ == "__main__":
    main()