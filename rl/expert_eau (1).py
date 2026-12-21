"""ITÉRATION D'EXPERT sur la décision d'eau du camion (continuer / base / lac / ravitailleur).

Le simulateur est le professeur. En cours de partie (camions = modèle de base, tout le reste en règles/modèles
figés), on copie l'état juste avant une décision d'eau. Sur cette copie, pour CHAQUE option, on force la décision
puis on rejoue H ticks avec plusieurs futurs aléatoires (les mêmes pour toutes les options) : on obtient le coût
de chaque option. La tête « eau » apprend à PRÉDIRE l'avantage de chaque option (coût moyen de l'état moins coût de l'option,
régression sur des étiquettes bruitées mais sans biais) ; en jeu, elle choisit l'option au meilleur avantage prédit.
(Un premier essai par minimisation directe du coût attendu avec ancrage KL n'apprenait rien : la tête imitée est
saturée, ses probabilités valent 0 ou 1 et le gradient s'annule.)

L'amélioration est mesurée HORS LIGNE sur des parties jamais vues (coût de l'option choisie par le modèle contre
celle du modèle de base, sur les mêmes états), sans biais de sélection : les coûts de test n'ont servi ni à
l'entraînement ni au choix de l'époque.

  python -m rl.expert_eau --parties 120 --val-parties 30 --test-parties 50
Seeds : entraînement 22000000+, validation 23000000+, test 24000000+. À lancer sans autre calcul en parallèle.
Données mises en cache dans rl/donnees/. Sortie : rl/modeles/camion_exp.pt.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import time
from multiprocessing import Pool, cpu_count

import numpy as np
import torch
import torch.nn.functional as Fn

import config as C
from simulation import Simulation
from rl import episode
from rl.agent_camion import PolitiqueCamionRL
from rl.agent_drone import PolitiqueDroneRL
from rl.borne_chef import valeur, _se
from rl.cerveau import Tete
from rl.obs_camion import desc_eau, contexte, N_EAU, N_GC

K_OPT = 4


class PolitiqueForcee:
    """Enveloppe du modèle de base : la PREMIÈRE décision d'eau après la copie est forcée ; elle est enregistrée,
    puis le futur aléatoire est tiré (même graine pour toutes les options : comparaison appariée)."""
    copie_regles = False

    def __init__(self, base, forcee, env, graine):
        self.base, self.forcee, self.env, self.graine = base, forcee, env, graine
        self.rec = None

    def choisir_cible(self, cam, cands, i_regles):
        return self.base.choisir_cible(cam, cands, i_regles)

    def choisir_eau(self, cam, opts, i_regles):
        i_base = self.base.choisir_eau(cam, opts, i_regles)
        if self.rec is not None:
            return i_base
        self.rec = {"X": desc_eau(cam, opts), "G": contexte(cam), "opts": list(opts), "base": int(i_base)}
        self.env.rng = np.random.default_rng(self.graine)      # le futur diffère après la décision seulement
        return opts.index(self.forcee) if self.forcee in opts else i_base


def _rollout(snap, forcee, graine, H):
    s = copy.deepcopy(snap)
    w = PolitiqueForcee(s.politique_camion, forcee, s.env, graine)
    for c in s.camions:
        c.agent_rl = w
    for _ in range(H):
        s.step()
    return valeur(s), w.rec


def _creer(seed, alea, pol_drone, pol_camion):
    sc = episode.tirer_scenario(seed, alea)
    C.SCENARIOS["_train"] = sc["foyers"]
    sim = Simulation(equipe=sc["equipe"], scenario="_train", difficulte=sc["difficulte"],
                     seed=seed, politique_drone=pol_drone, politique_camion=pol_camion)
    sim.feux_auto_periode = 0
    sim.definir_vent(sc["vent"])
    if sim.env.feu_intensite.sum() == 0:
        sim.env.ajouter_foyer(10, 10, 3)
    return sim, sc


def _init():
    torch.set_num_threads(1)


def _partie(arg):
    seed, drone, base_chemin, alea, n_pts, pas, H, reps = arg
    torch.set_num_threads(1)
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    base = PolitiqueCamionRL.charger(base_chemin)
    sim, sc = _creer(seed, alea, pd, base)
    env = sim.env
    departs = sorted(sc["departs_tardifs"])
    prises, prochain, calme, res = 0, 0, 0, []
    for t in range(1, episode.MAX_TICKS + 1):
        if departs and t == departs[0]:
            departs.pop(0)
            env.ajouter_feu_aleatoire()
        if prises < n_pts and t >= prochain and any(
                c.eau < 90.0 and c.feux_connus and c.etat in ("INTERVENTION", "EN_ROUTE")
                for c in sim.camions):
            prochain = t + pas
            snap = copy.deepcopy(sim)
            g0 = 10 ** 7 + (seed % 1_000_000) * 100 + prises * 10
            graines = [g0 + 1 + k for k in range(reps)]
            r0 = [_rollout(snap, "continuer", g, H) for g in graines]
            rec = r0[0][1]
            if rec is not None:
                K = len(rec["opts"])
                cout = np.zeros(K, np.float32)
                for i, nom in enumerate(rec["opts"]):
                    cout[i] = (np.mean([v for v, _ in r0]) if nom == "continuer" else
                               np.mean([_rollout(snap, nom, g, H)[0] for g in graines]))
                res.append({"X": rec["X"], "G": rec["G"], "C": cout, "base": rec["base"]})
                prises += 1
        sim.step()
        if int((env.feu_intensite > 0).sum()) == 0:
            calme += 1
            if calme >= episode.CALME_REQUIS and not departs:
                break
        else:
            calme = 0
    return res


def collecter(debut, n, a):
    cache = f"rl/donnees/expert_eau_{debut}_{n}_h{a.horizon}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        print(f"cache {cache} : {len(z['G'])} décisions")
        return [torch.from_numpy(z[k]) for k in ("X", "G", "M", "C", "B")]
    t0, items = time.time(), []
    taches = [(s, a.drone, a.base, not a.pas_alea, a.points, a.pas, a.horizon, a.reps)
              for s in range(debut, debut + n)]
    with Pool(a.processus, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_partie, taches), 1):
            items += r
            if i % 5 == 0 or i == n:
                print(f"  {i}/{n} parties | {len(items)} décisions | {time.time() - t0:.0f}s")
    N = len(items)
    X = np.zeros((N, K_OPT, N_EAU), np.float32)
    M = np.zeros((N, K_OPT), bool)
    G = np.zeros((N, N_GC), np.float32)
    Cm = np.zeros((N, K_OPT), np.float32)
    B = np.zeros(N, np.int64)
    for i, d in enumerate(items):
        k = len(d["C"])
        X[i, :k], M[i, :k], G[i], Cm[i, :k], B[i] = d["X"], True, d["G"], d["C"], d["base"]
    os.makedirs("rl/donnees", exist_ok=True)
    np.savez_compressed(cache, X=X, G=G, M=M, C=Cm, B=B)
    return [torch.from_numpy(v) for v in (X, G, M, Cm, B)]


def perte(net, X, G, M, Cm, scale):
    """Régression : le score de chaque option vise son avantage (coût moyen de l'état - coût de l'option)/échelle."""
    lg = net.eau(X, G, M)
    mf = M.float()
    cm = (Cm * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True)
    cible = -(Cm - cm) / scale
    return (((lg - cible) ** 2) * mf).sum() / mf.sum()


def evaluer(net, X, G, M, Cm, B):
    """Coût de l'option choisie par le modèle - coût de l'option du modèle de base (négatif = mieux)."""
    with torch.no_grad():
        idx = net.eau(X, G, M).argmax(1)
    ar = torch.arange(len(X))
    d = (Cm[ar, idx] - Cm[ar, B]).numpy()
    oracle = (Cm.masked_fill(~M, float("inf")).min(1).values - Cm[ar, B]).numpy()
    return d, oracle, float((idx != B).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parties", type=int, default=120)
    ap.add_argument("--val-parties", type=int, default=30)
    ap.add_argument("--test-parties", type=int, default=50)
    ap.add_argument("--debut", type=int, default=22_000_000)
    ap.add_argument("--val-debut", type=int, default=23_000_000)
    ap.add_argument("--test-debut", type=int, default=24_000_000)
    ap.add_argument("--points", type=int, default=6, help="décisions étudiées par partie")
    ap.add_argument("--pas", type=int, default=7, help="ticks minimum entre deux copies")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--reps", type=int, default=3, help="futurs aléatoires par option")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pas-alea", action="store_true")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--base", default="rl/modeles/camion_dag.pt")
    ap.add_argument("--sortie", default="rl/modeles/camion_exp.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    a = ap.parse_args()

    tr = collecter(a.debut, a.parties, a)
    va = collecter(a.val_debut, a.val_parties, a)
    te = collecter(a.test_debut, a.test_parties, a)
    print(f"décisions : entraînement {len(tr[1])} | validation {len(va[1])} | test {len(te[1])}")

    pol = PolitiqueCamionRL.charger(a.base)
    net = pol.cerveau
    torch.manual_seed(0)
    for p in net.parameters():
        p.requires_grad_(False)
    net.eau = Tete(N_EAU, N_GC)          # nouvelle tête (la tête imitée est saturée) ; la tête « cible » reste celle du modèle de base
    X, G, M, Cm, B = tr
    mf = M.float()
    ecart = (Cm - (Cm * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True))[M]
    scale = float(ecart.std()) + 1e-6
    opt = torch.optim.Adam(net.eau.parameters(), lr=a.lr, weight_decay=1e-4)
    meilleur, etat = 1e9, None
    for ep in range(1, a.epochs + 1):
        net.train()
        perm = torch.randperm(len(G))
        for i in range(0, len(perm), 64):
            j = perm[i:i + 64]
            opt.zero_grad()
            perte(net, X[j], G[j], M[j], Cm[j], scale).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = float(perte(net, *va[:4], scale))
        if pv < meilleur:
            meilleur, etat = pv, {k: v.clone() for k, v in net.eau.state_dict().items()}
        if ep % 10 == 0 or ep == 1:
            print(f"époque {ep:3d} | erreur de prédiction val {pv:.4f}{'  <- meilleur' if pv == meilleur else ''}")
    net.eau.load_state_dict(etat)
    net.eval()

    print("\nAmélioration HORS LIGNE (coût de l'option choisie - coût de l'option du modèle de base, "
          f"même état, horizon {a.horizon} ticks ; négatif = mieux) :")
    for nom, d in (("entraînement", tr), ("validation", va), ("TEST (non biaisé)", te)):
        diff, oracle, chg = evaluer(net, *d[:4], d[4])
        print(f"  {nom:18s}: {diff.mean():+.2f} ± {_se(diff):.2f} par décision "
              f"(modèle ≠ base dans {100 * chg:.0f} % des cas ; meilleure option, estimation optimiste : {oracle.mean():+.2f})")
    PolitiqueCamionRL(net).sauver(a.sortie)
    print(f"\n-> {a.sortie}")


if __name__ == "__main__":
    main()
