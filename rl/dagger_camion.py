"""DAgger pour les camions : le cerveau joue, les règles étiquettent ses situations.

  python -m rl.dagger_camion --tours 4 --parties 120 --processus 3
Départ : rl/modeles/camion_im.pt  ->  sortie : rl/modeles/camion_dag.pt
Vérifier ensuite : python -m rl.comparer --imite rl/modeles/camion_dag.pt
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import time
from multiprocessing import Pool, cpu_count

import torch

from rl import episode
from rl.cerveau_camion import CerveauCamion
from rl.agent_camion import PolitiqueCamionRL
from rl.agent_drone import PolitiqueDroneRL
from rl.imitation_camion import tenseurs, entrainer_tete


def _init():
    torch.set_num_threads(1)


def _collecter(arg):
    sd, mode, drone, seed = arg
    c = CerveauCamion()
    if sd is not None:
        c.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()})
    pol = PolitiqueCamionRL(c, mode=mode, trace=True)
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    episode.jouer(pd, seed, politique_camion=pol)
    return pol.trace


def etiqueter(trace):
    return [dict(t, a=t["label"]) for t in trace]      # l'étiquette = choix des règles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tours", type=int, default=4)
    ap.add_argument("--parties", type=int, default=120, help="parties par tour")
    ap.add_argument("--parties-init", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--depart", default="rl/modeles/camion_im.pt")
    ap.add_argument("--sortie", default="rl/modeles/camion_dag.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    torch.manual_seed(0)
    cerveau = CerveauCamion()
    cerveau.load_state_dict(torch.load(a.depart, map_location="cpu"))
    t0 = time.time()
    with Pool(a.processus, initializer=_init) as pool:
        res = pool.map(_collecter, [(None, "regles", a.drone, s)
                                    for s in range(100_000, 100_000 + a.parties_init)])
        donnees = [t for tr in res for t in tr]
        print(f"base initiale : {len(donnees)} décisions ({time.time() - t0:.0f}s)")
        for tour in range(1, a.tours + 1):
            sd = {k: v.numpy().copy() for k, v in cerveau.state_dict().items()}
            graines = range(300_000 + 1000 * tour, 300_000 + 1000 * tour + a.parties)
            res = pool.map(_collecter, [(sd, "dagger", a.drone, s) for s in graines])
            nouveaux = [t for tr in res for t in tr]
            donnees += nouveaux
            print(f"\n=== tour {tour}/{a.tours} : +{len(nouveaux)} décisions "
                  f"(total {len(donnees)}) ({time.time() - t0:.0f}s)")
            lab = etiqueter(donnees)
            for kind in ("cible", "eau"):
                entrainer_tete(cerveau, kind, tenseurs(lab, kind), a.epochs)
            PolitiqueCamionRL(cerveau).sauver(a.sortie)
    print("modèle sauvegardé :", a.sortie)


if __name__ == "__main__":
    main()
