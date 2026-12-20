"""PPO des camions (têtes cible et eau). Les drones sont figés (drone_im.pt), le Chef est en règles.

  python -m rl.ppo_camion --iterations 150 --episodes 24 --processus 3
À lancer depuis la racine du projet, après rl.imitation et rl.imitation_camion.

Réduction du bruit :
  - récompense de chaque partie mise à l'échelle par la difficulté de la seed (coût des règles)
  - validation APPARIÉE : même seeds que les règles, on regarde la différence moyenne ± erreur-type
  - ancrage (KL) vers le modèle imité pour ne pas dériver
  - température d'exploration : sans elle le modèle imité est quasi déterministe
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import csv
import time
from multiprocessing import Pool, cpu_count

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

import config as C
from simulation import Simulation
from rl import episode
from rl.cerveau_camion import CerveauCamion
from rl.agent_camion import PolitiqueCamionRL
from rl.agent_drone import PolitiqueDroneRL
from rl.obs_camion import N_GC, N_CC, N_EAU
from rl.obs import K_MAX

N_GLOB = 7                       # état global vu par la critique (entraînement seulement)
N_S = N_GC + N_GLOB + 2          # contexte du camion + état global + type de décision
NB_DESC = {"cible": N_CC, "eau": N_EAU}
KINDS = ("cible", "eau")
GAMMA = 0.97


class Critique(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_S, 64), nn.Tanh(),
                                 nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, s):
        return self.net(s).squeeze(-1)


# ------------------------------------------------------------------
#  Une partie d'entraînement
# ------------------------------------------------------------------
def rollout(pol_c, pol_d, seed, ech, w_ind, alea=False, max_ticks=episode.MAX_TICKS):
    sc = episode.tirer_scenario(seed, alea)
    C.SCENARIOS["_train"] = sc["foyers"]
    sim = Simulation(equipe=sc["equipe"], scenario="_train", difficulte=sc["difficulte"],
                     seed=seed, politique_drone=pol_d, politique_camion=pol_c)
    sim.feux_auto_periode = 0
    sim.definir_vent(sc["vent"])
    env = sim.env
    if env.feu_intensite.sum() == 0:
        env.ajouter_foyer(10, 10, 3)

    departs = sorted(sc["departs_tardifs"])
    flam0 = max(1, int(env.flammable_initial))
    mais0 = max(1, int(env.maisons_initial))
    ids = [c.id for c in sim.camions]
    rt = np.zeros(max_ticks + 2)
    ri = {i: np.zeros(max_ticks + 2) for i in ids}
    gs = np.zeros((max_ticks + 2, N_GLOB), np.float32)

    flam_p = int(np.isin(env.type_terrain, (1, 2)).sum())
    mais_p = int((env.type_terrain == 2).sum())
    n_p = int((env.feu_intensite > 0).sum())
    elim_p = {c.id: c.nb_cases_eteintes for c in sim.camions}
    crash_p, calme, T, proxy = 0, 0, 0, 0.0

    for t in range(1, max_ticks + 1):
        T = t
        if departs and t == departs[0]:
            departs.pop(0)
            env.ajouter_feu_aleatoire()
        cams = sim.camions
        nc = max(1, len(cams))
        gs[t] = [min(n_p, 300) / 100.0, mais_p / mais0, (flam0 - flam_p) / flam0,
                 sum(c.etat == "DISPONIBLE" for c in cams) / nc,
                 sum(c.eau for c in cams) / (100.0 * nc),
                 sum(c.etat == "INTERVENTION" for c in cams) / nc, t / 300.0]
        pol_c.t = t
        sim.step()

        brule = env.feu_intensite > 0
        n = int(brule.sum())
        flam = int(np.isin(env.type_terrain, (1, 2)).sum())
        mais = int((env.type_terrain == 2).sum())
        r = (flam_p - flam) + 8.0 * (mais_p - mais) + 0.01 * n \
            + 5.0 * (sim.drones_crashes - crash_p)
        if n:
            connu = np.zeros_like(brule)
            for d in sim.drones:
                connu |= d.carte.feu_connu > 0
            r += 0.1 * (1.0 - float((connu & brule).sum()) / n)
            calme = 0
        else:
            calme += 1
        proxy += r
        rt[t] = -r * ech                                         # part équipe
        for c in sim.camions:                                    # part individuelle
            ri[c.id][t] = (c.nb_cases_eteintes - elim_p[c.id]) * ech
            elim_p[c.id] = c.nb_cases_eteintes
        flam_p, mais_p, n_p, crash_p = flam, mais, n, sim.drones_crashes
        if n == 0 and calme >= episode.CALME_REQUIS and not departs:
            break

    Gt = np.zeros(T + 2)
    Gi = {i: np.zeros(T + 2) for i in ids}
    for k in range(T, 0, -1):
        Gt[k] = rt[k] + GAMMA * Gt[k + 1]
        for i in ids:
            Gi[i][k] = ri[i][k] + GAMMA * Gi[i][k + 1]

    out = {"proxy": float(proxy)}
    for kind in KINDS:
        items = [d for d in pol_c.trace if d["kind"] == kind]
        n, nd = len(items), NB_DESC[kind]
        X = np.zeros((n, K_MAX, nd), np.float32)
        M = np.zeros((n, K_MAX), bool)
        A = np.zeros(n, np.int64)
        LP = np.zeros(n, np.float32)
        S = np.zeros((n, N_S), np.float32)
        R = np.zeros(n, np.float32)
        oh = np.array([1.0, 0.0] if kind == "cible" else [0.0, 1.0], np.float32)
        for i, d in enumerate(items):
            k = len(d["X"])
            X[i, :k], M[i, :k], A[i], LP[i] = d["X"], True, d["a"], d["lp"]
            S[i] = np.concatenate([d["G"], gs[d["t"]], oh])
            R[i] = Gt[d["t"]] + w_ind * Gi[d["agent"]][d["t"]]
        out[kind] = dict(X=X, M=M, A=A, LP=LP, S=S, R=R)
    return out


# ------------------------------------------------------------------
#  Workers
# ------------------------------------------------------------------
def _init():
    torch.set_num_threads(1)


def _pol_drone(chemin):
    return PolitiqueDroneRL.charger(chemin) if chemin and os.path.exists(chemin) else None


def _cerveau(sd):
    c = CerveauCamion()
    c.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()})
    return c


def _tache_rollout(arg):
    sd, drone_path, seed, base, temp, w_ind, normaliser, alea = arg
    pol_c = PolitiqueCamionRL(_cerveau(sd), mode="echantillon", trace=True)
    pol_c.temp = temp
    ech = 20.0 / (base + 100.0) if normaliser else 0.02
    return rollout(pol_c, _pol_drone(drone_path), seed, ech, w_ind, alea)


def _tache_cout(arg):
    """sd None = camions en règles."""
    sd, drone_path, seed, alea = arg
    pol_c = None if sd is None else PolitiqueCamionRL(_cerveau(sd))
    return episode.jouer(_pol_drone(drone_path), seed, alea_equipe=alea,
                         politique_camion=pol_c)["cout"]


def bases(pool, seeds, drone_path, alea=False):
    """Coût de la référence (drones figés + camions en règles), mis en cache."""
    nom = os.path.splitext(os.path.basename(drone_path or "regles"))[0]
    cache = f"rl/modeles/base_{nom}{'_alea' if alea else ''}.csv"
    d = {}
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            for ligne in list(csv.reader(f))[1:]:
                d[int(ligne[0])] = float(ligne[1])
    manque = [s for s in seeds if s not in d]
    if manque:
        print(f"calcul de la référence sur {len(manque)} seeds...")
        res = pool.map(_tache_cout, [(None, drone_path, s, alea) for s in manque])
        d.update(zip(manque, res))
        os.makedirs("rl/modeles", exist_ok=True)
        with open(cache, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["seed", "cout"])
            w.writerows(sorted(d.items()))
    return d


def valider(pool, sd, drone_path, vs, base_val, alea=False):
    c = np.array(pool.map(_tache_cout, [(sd, drone_path, s, alea) for s in vs]))
    diff = c - np.array([base_val[s] for s in vs])
    return float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff))), float(c.mean())


# ------------------------------------------------------------------
#  PPO
# ------------------------------------------------------------------
def fusion(res, kind):
    return {k: torch.from_numpy(np.concatenate([r[kind][k] for r in res]))
            for k in ("X", "M", "A", "LP", "S", "R")}


def mise_a_jour(cerveau, ref, critique, opt, data, a):
    params = list(cerveau.parameters()) + list(critique.parameters())
    for B in data.values():
        with torch.no_grad():
            adv = B["R"] - critique(B["S"])
            B["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = []
    for _ in range(a.epochs):
        for kind, B in data.items():
            n = len(B["R"])
            perm = torch.randperm(n)
            tete, rtete = cerveau.tete(kind), ref.tete(kind)
            for i in range(0, n, a.minibatch):
                ix = perm[i:i + a.minibatch]
                X, M, S = B["X"][ix], B["M"][ix], B["S"][ix]
                Gc = S[:, :N_GC]
                lg = tete(X, Gc, M) / a.temp
                dist = Categorical(logits=lg)
                ratio = (dist.log_prob(B["A"][ix]) - B["LP"][ix]).exp()
                adv = B["adv"][ix]
                l_pi = -torch.min(ratio * adv,
                                  ratio.clamp(1 - a.clip, 1 + a.clip) * adv).mean()
                l_v = ((critique(S) - B["R"][ix]) ** 2).mean()
                ent = dist.entropy().mean()
                with torch.no_grad():
                    lr_ = torch.log_softmax(rtete(X, Gc, M) / a.temp, dim=-1)
                kl = (lr_.exp() * (lr_ - torch.log_softmax(lg, dim=-1))).sum(-1).mean()
                loss = l_pi + a.cv * l_v - a.entropie * ent + a.ancrage * kl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
                stats.append((l_pi.item(), l_v.item(), ent.item(), kl.item()))
    return np.mean(stats, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--episodes", type=int, default=24, help="parties par itération")
    ap.add_argument("--pool", type=int, default=200, help="seeds d'entraînement")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropie", type=float, default=0.01)
    ap.add_argument("--cv", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=3.0, help="température d'exploration")
    ap.add_argument("--ancrage", type=float, default=0.02, help="poids du KL vers le modèle imité")
    ap.add_argument("--w-ind", type=float, default=0.3, help="poids de la récompense individuelle")
    ap.add_argument("--pas-normaliser", action="store_true")
    ap.add_argument("--equipe-alea", action="store_true", help="équipes de tailles variées")
    ap.add_argument("--difficiles", action="store_true", help="seeds où les règles perdent le plus")
    ap.add_argument("--val-seeds", type=int, default=60)
    ap.add_argument("--val-periode", type=int, default=5)
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--depart", default="rl/modeles/camion_im.pt")
    ap.add_argument("--sortie", default="rl/modeles/camion_ppo.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.graine)
    rng = np.random.default_rng(a.graine)
    cerveau = CerveauCamion()
    cerveau.load_state_dict(torch.load(a.depart, map_location="cpu"))
    ref = copy.deepcopy(cerveau)
    for p in ref.parameters():
        p.requires_grad_(False)
    critique = Critique()
    opt = torch.optim.Adam(list(cerveau.parameters()) + list(critique.parameters()), lr=a.lr)

    pool_seeds = list(range(200_000, 200_000 + a.pool))
    vs = [5_000_000 + i for i in range(a.val_seeds)]
    log = os.path.splitext(a.sortie)[0] + "_log.csv"
    os.makedirs(os.path.dirname(a.sortie) or ".", exist_ok=True)

    def etat():
        return {k: v.numpy().copy() for k, v in cerveau.state_dict().items()}

    with Pool(a.processus, initializer=_init) as pool, \
            open(log, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["it", "proxy_train", "n_cible", "n_eau", "loss_pi", "loss_v", "entropie",
                    "kl", "val_diff", "val_se", "secondes"])
        base_tr = bases(pool, pool_seeds, a.drone, a.equipe_alea)
        base_val = bases(pool, vs, a.drone, a.equipe_alea)
        tirables = pool_seeds
        if a.difficiles:
            med = np.median([base_tr[s] for s in pool_seeds])
            tirables = [s for s in pool_seeds if base_tr[s] >= med]

        d0, se0, _ = valider(pool, etat(), a.drone, vs, base_val, a.equipe_alea)
        print(f"départ (modèle imité) : différence vs règles {d0:+.1f} ± {se0:.1f}")
        meilleur = d0
        PolitiqueCamionRL(cerveau).sauver(a.sortie)

        for it in range(1, a.iterations + 1):
            t0 = time.time()
            sd = etat()
            seeds = rng.choice(tirables, a.episodes, replace=False)
            res = pool.map(_tache_rollout, [
                (sd, a.drone, int(s), base_tr[int(s)], a.temp, a.w_ind, not a.pas_normaliser, a.equipe_alea)
                for s in seeds])
            data = {k: fusion(res, k) for k in KINDS if sum(len(r[k]["A"]) for r in res) > 0}
            l_pi, l_v, ent, kl = mise_a_jour(cerveau, ref, critique, opt, data, a)
            proxy = float(np.mean([r["proxy"] for r in res]))
            nc = sum(len(r["cible"]["A"]) for r in res)
            ne = sum(len(r["eau"]["A"]) for r in res)
            vd = vse = ""
            if it % a.val_periode == 0:
                vd, vse, _ = valider(pool, etat(), a.drone, vs, base_val, a.equipe_alea)
                if vd < meilleur:
                    meilleur = vd
                    PolitiqueCamionRL(cerveau).sauver(a.sortie)
                    vd_txt = f"{vd:+.1f} ± {vse:.1f}  <- sauvegardé"
                else:
                    vd_txt = f"{vd:+.1f} ± {vse:.1f}"
            w.writerow([it, round(proxy, 1), nc, ne, round(l_pi, 4), round(l_v, 4),
                        round(ent, 3), round(kl, 4), vd if vd == "" else round(vd, 2),
                        vse if vse == "" else round(vse, 2), round(time.time() - t0, 1)])
            f.flush()
            print(f"it {it:3d} | proxy {proxy:7.1f} | décisions {nc}/{ne} | ent {ent:.2f} "
                  f"| kl {kl:.3f}" + (f" | val vs règles {vd_txt}" if vd != "" else ""))


if __name__ == "__main__":
    main()