"""ITÉRATION D'EXPERT v2 : décision d'eau du camion (continuer / base / lac / ravitailleur).

Corrections par rapport à la v1 :
  1. horizon par défaut 120 ticks (au lieu de 60) : un aller-retour de recharge
     (trajet + remplissage + retour) tient presque toujours dans la fenêtre, donc les
     étiquettes ne favorisent plus systématiquement « continuer » ;
  2. décisions copiées quand l'eau est vraiment basse (seuil 55 par défaut, au lieu de 90),
     et on vise le camion le plus vide : les cas utiles remplacent les cas faciles ;
  3. plus de futurs par option (4 par défaut) et plus de décisions par partie (6) :
     les étiquettes sont moins bruitées ;
  4. nouveaux descripteurs tactiques : distance au feu connu, nombre de feux connus,
     alerte maison, maisons connues, autres camions proches ; et pour chaque option,
     le temps d'aller-retour estimé. Une petite tête remplace l'ancienne (saturée).

Le simulateur reste le professeur : pour chaque option, on force le choix sur une copie
de l'état, on rejoue H ticks avec les mêmes futurs aléatoires, et on mesure le coût
(cases brûlées + cases en feu + 8 x maisons perdues). La tête apprend l'avantage de
chaque option (coût moyen de l'état - coût de l'option), puis choisit le meilleur.

La référence est le comportement des RÈGLES (aucun modèle .pt n'est nécessaire).

  python -m rl.expert_eau_v2
  python -m rl.expert_eau_v2 --parties 30 --points 4 --horizon 60 --reps 2  (essai rapide)
  python -m rl.expert_eau_v2 --sans-comparaison

Seeds : entraînement 22000000+, validation 23000000+, test 24000000+,
comparaison en partie complète 26000000+. À lancer depuis la racine du projet.
Sortie : rl/modeles/camion_eau_plus.pt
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
import torch.nn as nn

import config as C
from simulation import Simulation
from rl import episode, stats_comparaison
from rl.agent_drone import PolitiqueDroneRL
from rl.borne_chef import valeur, _se
from agents import camion as _cam
from agents.navigation import cheb

K_OPT = 4
OPTIONS = ("continuer", "base", "lac", "ravitailleur")
N_EAU2 = 9       # 4 one-hot + distance + temps + aller-retour + manque + direct
N_GC2 = 14       # 9 du contexte d'origine + 5 tactiques


# ------------------------------------------------------------------
#  Observation
# ------------------------------------------------------------------
def contexte_plus(cam):
    """Contexte du camion : 9 valeurs d'origine + 5 valeurs tactiques."""
    T = float(cam.taille)
    fid = cam.foyer["id"] if cam.foyer else None
    ncouv = (sum(1 for e in cam.couverts.get(fid, {}).values() if e > cam.tick)
             if fid is not None else 0)
    pos = (cam.x, cam.y)
    dbase = cheb(pos, cam.base_position) / T
    dlac = cheb(pos, cam.lac_position) / T if cam.lac_position is not None else 1.0

    dfeu = min((cheb(pos, c) for c in cam.feux_connus), default=int(T)) / T
    nfeu = min(len(cam.feux_connus), 40) / 40.0
    alerte = 1.0 if (cam.defense is not None or cam.alertes_vues) else 0.0
    maisons = sum(1 for t in cam.memoire.terrain.values() if t == 2)
    autres = sum(1 for p, _, tk in cam.pos_autres.values()
                 if tk >= cam.tick - 5 and cheb(pos, p) <= 10)

    return np.array([
        cam.eau / cam.capacite_max, 1.0 if cam.autonome else 0.0,
        min(len(cam.feux_connus), 50) / 50.0, min(ncouv, 4) / 4.0,
        cam.x / T, cam.y / T, dbase, dlac, min(cam.tick, 300) / 300.0,
        dfeu, nfeu, alerte, min(maisons, 25) / 25.0, min(autres, 4) / 4.0,
    ], dtype=np.float32)


def desc_eau_plus(cam, opts):
    """Descripteurs de chaque option : 4 one-hot + 5 valeurs chiffrées."""
    T = float(cam.taille)
    pos = (cam.x, cam.y)
    manque = cam.capacite_max - cam.eau
    rows = []
    for o in opts:
        oh = [1.0 if o == k else 0.0 for k in OPTIONS]
        if o == "base":
            d = cheb(pos, cam.base_position)
            t = d + manque / _cam.TAUX_BASE
            retour = 2 * d + manque / _cam.TAUX_BASE
            direct = 1.0
        elif o == "lac" and cam.lac_position is not None:
            d = cheb(pos, cam.lac_position)
            t = max(0, d - 3) + manque / _cam.TAUX_LAC
            retour = 2 * d + manque / _cam.TAUX_LAC
            direct = 1.0
        elif o == "ravitailleur":
            d = 0.0
            t = float(_cam.DELAI_ATTENTE_EAU)
            retour = t + manque / _cam.TAUX_BASE
            direct = 0.0
        else:                                   # continuer
            d = t = retour = direct = 0.0
        rows.append(oh + [d / T, min(t, 150.0) / 100.0, min(retour, 250.0) / 200.0,
                          manque / cam.capacite_max, direct])
    return np.array(rows, dtype=np.float32)


# ------------------------------------------------------------------
#  Politiques
# ------------------------------------------------------------------
class PolitiqueRegles:
    """Comportement de base : les règles d'origine (0 = choix des règles)."""
    copie_regles = True

    def choisir_cible(self, cam, cands, i_regles):
        return 0

    def choisir_eau(self, cam, opts, i_regles):
        return int(i_regles)


class PolitiqueForcee(PolitiqueRegles):
    """Force la première décision d'eau après la copie, et enregistre l'observation."""

    def __init__(self, forcee, env, graine):
        self.forcee, self.env, self.graine = forcee, env, graine
        self.rec = None

    def choisir_eau(self, cam, opts, i_regles):
        if self.rec is None:
            self.rec = {"X": desc_eau_plus(cam, opts), "G": contexte_plus(cam),
                        "opts": list(opts), "base": int(i_regles)}
            self.env.rng = np.random.default_rng(self.graine)
        return opts.index(self.forcee) if self.forcee in opts else int(i_regles)


class TeteEau(nn.Module):
    """Petit réseau partagé entre options : (descripteurs + contexte) -> score."""

    def __init__(self, n_desc=N_EAU2, n_ctx=N_GC2, h=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_desc + n_ctx, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, 1))

    def forward(self, X, G, M):
        B, K, _ = X.shape
        entree = torch.cat([X, G[:, None, :].expand(-1, K, -1)], dim=-1)
        return self.net(entree).squeeze(-1).masked_fill(~M, -1e9)


class PolitiqueEau:
    """Politique de production : cible = règles, eau = tête apprise."""
    copie_regles = True

    def __init__(self, tete):
        self.tete = tete

    def appliquer(self, cam):
        cam.agent_rl = self

    def choisir_cible(self, cam, cands, i_regles):
        return 0

    def choisir_eau(self, cam, opts, i_regles):
        X = desc_eau_plus(cam, opts)
        G = contexte_plus(cam)
        with torch.no_grad():
            lg = self.tete(torch.from_numpy(X)[None], torch.from_numpy(G)[None],
                           torch.ones(1, len(X), dtype=torch.bool))[0]
        return int(lg.argmax())


def sauver_tete(tete, chemin, h):
    os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
    torch.save({"format": "eau_plus_v1", "n_desc": N_EAU2, "n_ctx": N_GC2, "h": h,
                "etat": tete.state_dict()}, chemin)


def charger_tete(chemin):
    d = torch.load(chemin, map_location="cpu")
    tete = TeteEau(d["n_desc"], d["n_ctx"], d["h"])
    tete.load_state_dict(d["etat"])
    tete.eval()
    return tete


# ------------------------------------------------------------------
#  Collecte
# ------------------------------------------------------------------
def _creer(seed, alea, pol_drone):
    sc = episode.tirer_scenario(seed, alea)
    C.SCENARIOS["_train"] = sc["foyers"]
    sim = Simulation(equipe=sc["equipe"], scenario="_train", difficulte=sc["difficulte"],
                     seed=seed, politique_drone=pol_drone)
    sim.feux_auto_periode = 0
    sim.definir_vent(sc["vent"])
    if sim.env.feu_intensite.sum() == 0:
        sim.env.ajouter_foyer(10, 10, 3)
    return sim, sc


def _rollout(snap, cam_id, forcee, graine, H):
    s = copy.deepcopy(snap)
    w = PolitiqueForcee(forcee, s.env, graine)
    for c in s.camions:
        if c.id == cam_id:
            c.agent_rl = w
    for _ in range(H):
        s.step()
    return valeur(s), w.rec


def _init():
    torch.set_num_threads(1)


def _partie(arg):
    seed, drone, alea, n_pts, pas, H, reps, seuil = arg
    torch.set_num_threads(1)
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    sim, sc = _creer(seed, alea, pd)
    env = sim.env
    departs = sorted(sc["departs_tardifs"])
    prises, prochain, calme, res = 0, 0, 0, []

    for t in range(1, episode.MAX_TICKS + 1):
        if departs and t == departs[0]:
            departs.pop(0)
            env.ajouter_feu_aleatoire()

        cand = None
        if prises < n_pts and t >= prochain:
            cs = [c for c in sim.camions
                  if c.eau < seuil and c.feux_connus
                  and c.etat in ("INTERVENTION", "EN_ROUTE")]
            if cs:
                cand = min(cs, key=lambda c: c.eau)

        if cand is not None:
            prochain = t + pas
            snap = copy.deepcopy(sim)
            g0 = 10 ** 7 + (seed % 1_000_000) * 100 + prises * 10
            graines = [g0 + 1 + k for k in range(reps)]
            r0 = [_rollout(snap, cand.id, "continuer", g, H) for g in graines]
            rec = r0[0][1]
            if rec is not None and len(rec["opts"]) >= 2:
                K = len(rec["opts"])
                cout = np.zeros(K, np.float32)
                for i, nom in enumerate(rec["opts"]):
                    cout[i] = (np.mean([v for v, _ in r0]) if nom == "continuer" else
                               np.mean([_rollout(snap, cand.id, nom, g, H)[0]
                                        for g in graines]))
                res.append({"X": rec["X"], "G": rec["G"], "C": cout,
                            "base": rec["base"]})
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
    cache = (f"rl/donnees/eau2_{debut}_{n}_s{a.seuil_eau}_p{a.points}_"
             f"{a.pas}_h{a.horizon}_r{a.reps}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        print(f"cache {cache} : {len(z['G'])} décisions")
        return [torch.from_numpy(z[k]) for k in ("X", "G", "M", "C", "B")]
    t0, items = time.time(), []
    taches = [(s, a.drone, a.alea, a.points, a.pas, a.horizon, a.reps, a.seuil_eau)
              for s in range(debut, debut + n)]
    with Pool(a.processus, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_partie, taches), 1):
            items += r
            if i % 5 == 0 or i == n:
                print(f"  {i}/{n} parties | {len(items)} décisions | {time.time() - t0:.0f}s")
    if not items:
        raise SystemExit("Aucune décision collectée. Baissez --seuil-eau ou augmentez --pas ?")

    N = len(items)
    X = np.zeros((N, K_OPT, N_EAU2), np.float32)
    M = np.zeros((N, K_OPT), bool)
    G = np.zeros((N, N_GC2), np.float32)
    Cm = np.zeros((N, K_OPT), np.float32)
    B = np.zeros(N, np.int64)
    for i, d in enumerate(items):
        k = len(d["C"])
        X[i, :k], M[i, :k], G[i], Cm[i, :k], B[i] = d["X"], True, d["G"], d["C"], d["base"]
    os.makedirs("rl/donnees", exist_ok=True)
    np.savez_compressed(cache, X=X, G=G, M=M, C=Cm, B=B)
    return [torch.from_numpy(v) for v in (X, G, M, Cm, B)]


# ------------------------------------------------------------------
#  Entraînement et mesure
# ------------------------------------------------------------------
def perte(tete, X, G, M, Cm, scale):
    """Régression : chaque option vise son avantage (coût moyen - coût de l'option)."""
    lg = tete(X, G, M)
    mf = M.float()
    cm = (Cm * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True)
    cible = -(Cm - cm) / scale
    return (((lg - cible) ** 2) * mf).sum() / mf.sum()


def evaluer(tete, X, G, M, Cm, B):
    with torch.no_grad():
        idx = tete(X, G, M).argmax(1)
    ar = torch.arange(len(X))
    d = (Cm[ar, idx] - Cm[ar, B]).numpy()
    oracle = (Cm.masked_fill(~M, float("inf")).min(1).values - Cm[ar, B]).numpy()
    return d, oracle, float((idx != B).float().mean())


def entrainer(tr, va, a):
    X, G, M, Cm, B = tr
    mf = M.float()
    ecart = (Cm - (Cm * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True))[M]
    scale = float(ecart.std()) + 1e-6

    torch.manual_seed(0)
    tete = TeteEau(N_EAU2, N_GC2, a.h)
    opt = torch.optim.Adam(tete.parameters(), lr=a.lr, weight_decay=a.wd)
    meilleur, meilleur_etat, attente = 1e9, None, 0
    for ep in range(1, a.epochs + 1):
        tete.train()
        perm = torch.randperm(len(G))
        for i in range(0, len(perm), a.batch):
            j = perm[i:i + a.batch]
            opt.zero_grad()
            perte(tete, X[j], G[j], M[j], Cm[j], scale).backward()
            opt.step()
        tete.eval()
        with torch.no_grad():
            pv = float(perte(tete, *va[:4], scale))
        if pv < meilleur - 1e-5:
            meilleur, attente = pv, 0
            meilleur_etat = copy.deepcopy(tete.state_dict())
        else:
            attente += 1
        if ep % 10 == 0 or ep == 1:
            print(f"époque {ep:3d} | erreur val {pv:.4f} | meilleure {meilleur:.4f}"
                  f" | patience {attente}/{a.patience}")
        if attente >= a.patience:
            print(f"arrêt anticipé à l'époque {ep}")
            break
    if meilleur_etat is not None:
        tete.load_state_dict(meilleur_etat)
    tete.eval()
    return tete, scale


# ------------------------------------------------------------------
#  Comparaison en partie complète
# ------------------------------------------------------------------
def _etat_np(tete):
    return {k: v.detach().cpu().numpy().copy() for k, v in tete.state_dict().items()}


def _tete_depuis(sd, h):
    t = TeteEau(N_EAU2, N_GC2, h)
    t.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()})
    t.eval()
    return t


def _cout_partie(arg):
    sd, h, seed, drone, alea, appris = arg
    torch.set_num_threads(1)
    pd = PolitiqueDroneRL.charger(drone) if drone and os.path.exists(drone) else None
    if appris:
        r = episode.jouer(pd, seed, alea_equipe=alea,
                          politique_camion=PolitiqueEau(_tete_depuis(sd, h)))
    else:
        r = episode.jouer(pd, seed, alea_equipe=alea)
    return r["cout"], r["maisons_perdues"], r["cases_brulees"]


def comparer(tete, a):
    seeds = [a.comp_debut + i for i in range(a.comp_seeds)]
    sd, res, t0 = _etat_np(tete), {}, time.time()
    with Pool(a.processus, initializer=_init) as pool:
        for nom, appris in (("règles", False), ("camion eau+", True)):
            res[nom] = np.array(pool.map(
                _cout_partie, [(sd, a.h, s, a.drone, a.alea, appris) for s in seeds]))
            print(f"{nom} : {len(seeds)} parties en {time.time() - t0:.0f}s")
    stats_comparaison.afficher(res, "camion eau+", seeds, a.alea)


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parties", type=int, default=150)
    ap.add_argument("--val-parties", type=int, default=30)
    ap.add_argument("--test-parties", type=int, default=50)
    ap.add_argument("--debut", type=int, default=22_000_000)
    ap.add_argument("--val-debut", type=int, default=23_000_000)
    ap.add_argument("--test-debut", type=int, default=24_000_000)
    ap.add_argument("--points", type=int, default=6, help="décisions étudiées par partie")
    ap.add_argument("--pas", type=int, default=5, help="ticks minimum entre deux copies")
    ap.add_argument("--seuil-eau", type=float, default=55.0,
                    help="on copie l'état quand l'eau est sous ce seuil")
    ap.add_argument("--horizon", type=int, default=120)
    ap.add_argument("--reps", type=int, default=4, help="futurs aléatoires par option")
    ap.add_argument("--h", type=int, default=32, help="largeur du réseau")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--sortie", default="rl/modeles/camion_eau_plus.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    ap.add_argument("--alea", action="store_true", help="équipes de tailles variées")
    ap.add_argument("--comp-seeds", type=int, default=200)
    ap.add_argument("--comp-debut", type=int, default=26_000_000)
    ap.add_argument("--sans-comparaison", action="store_true")
    a = ap.parse_args()

    print(f"Collecte : {a.parties} parties, eau < {a.seuil_eau:.0f}, "
          f"horizon {a.horizon}, {a.reps} futurs par option")
    tr = collecter(a.debut, a.parties, a)
    va = collecter(a.val_debut, a.val_parties, a)
    te = collecter(a.test_debut, a.test_parties, a)
    print(f"décisions : entraînement {len(tr[1])} | validation {len(va[1])} | test {len(te[1])}")

    tete, scale = entrainer(tr, va, a)
    sauver_tete(tete, a.sortie, a.h)

    print("\nAmélioration HORS LIGNE (coût choisi - coût des règles, même état ;"
          f" horizon {a.horizon} ticks ; négatif = mieux) :")
    for nom, d in (("entraînement", tr), ("validation", va), ("TEST (non biaisé)", te)):
        diff, oracle, chg = evaluer(tete, *d[:4], d[4])
        print(f"  {nom:18s}: {diff.mean():+.2f} ± {_se(diff):.2f} par décision "
              f"(modèle ≠ règles dans {100 * chg:.0f} % des cas ; "
              f"oracle optimiste : {oracle.mean():+.2f})")

    if not a.sans_comparaison:
        print("\nComparaison en partie complète :")
        comparer(tete, a)
    print(f"\n-> {a.sortie}")


if __name__ == "__main__":
    main()
