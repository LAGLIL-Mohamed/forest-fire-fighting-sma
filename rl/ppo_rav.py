"""PPO du ravitailleur. Les drones sont figés (drone_im.pt), camions et Chef restent en règles.

  python -m rl.ppo_rav --iterations 80 --episodes 12 --processus 3
À lancer depuis la racine du projet, après rl.imitation_rav.

Récompense = gain de la partie entière (feu éteint, maisons sauvées), plus une part
ravitailleur : eau UTILE (reçue par un camion en attente ou à court d'eau), moins l'eau
PERDUE (non demandée ou trop-plein), les camions bloqués en attente et les camions à sec.
Validation appariée : mêmes seeds que les règles, différence moyenne ± erreur-type.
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
from rl.cerveau_rav import CerveauRav
from rl.agent_rav import PolitiqueRavRL
from rl.agent_drone import PolitiqueDroneRL
from rl.obs import K_MAX
from rl.obs_rav import N_GR, N_RC, N_RD, N_RP
from rl.ppo_camion import bases            # même référence « règles partout », cache partagé
from rl.ppo_camion import _init

N_GLOB = 8                       # état global vu par la critique (entraînement seulement)
N_S = N_GR + N_GLOB
GAMMA = 0.98                     # plus long que le camion : un trajet au lac dure ~30 ticks
REW_EAU = 0.02                   # gain par unité d'eau utile
REW_EAU_PERDUE = 0.02            # pénalité par unité d'eau livrée sans être utile
REW_ATTENTE = 0.05               # pénalité par tick et par camion bloqué en attente
REW_SEC = 0.05                   # pénalité par camion à sec (réservoir vide)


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
def rollout(pol_r, pol_d, seed, ech, w_ind, alea=False, max_ticks=episode.MAX_TICKS):
    sc = episode.tirer_scenario(seed, alea)
    C.SCENARIOS["_train"] = sc["foyers"]
    sim = Simulation(equipe=sc["equipe"], scenario="_train", difficulte=sc["difficulte"],
                     seed=seed, politique_drone=pol_d, politique_ravitailleur=pol_r)
    sim.feux_auto_periode = 0
    sim.definir_vent(sc["vent"])
    env = sim.env
    if env.feu_intensite.sum() == 0:
        env.ajouter_foyer(10, 10, 3)

    departs = sorted(sc["departs_tardifs"])
    flam0 = max(1, int(env.flammable_initial))
    mais0 = max(1, int(env.maisons_initial))
    rt = np.zeros(max_ticks + 2)
    ri = np.zeros(max_ticks + 2)
    gs = np.zeros((max_ticks + 2, N_GLOB), np.float32)

    flam_p = int(np.isin(env.type_terrain, (1, 2)).sum())
    mais_p = int((env.type_terrain == 2).sum())
    n_p = int((env.feu_intensite > 0).sum())
    eau_p, perte_p, crash_p, calme, T, proxy = 0.0, 0.0, 0, 0, 0, 0.0

    for t in range(1, max_ticks + 1):
        T = t
        if departs and t == departs[0]:
            departs.pop(0)
            env.ajouter_feu_aleatoire()
        cams = sim.camions
        nc = max(1, len(cams))
        attente = sum(1 for c in cams if c.etat == "DEMANDE_EAU")
        sec = sum(1 for c in cams if c.eau <= 0.01)
        gs[t] = [min(n_p, 300) / 100.0, mais_p / mais0, (flam0 - flam_p) / flam0,
                 sum(c.etat == "DISPONIBLE" for c in cams) / nc,
                 sum(c.eau for c in cams) / (100.0 * nc),
                 sum(c.etat == "INTERVENTION" for c in cams) / nc,
                 t / 300.0, attente / nc]
        sim.step()

        brule = env.feu_intensite > 0
        n = int(brule.sum())
        flam = int(np.isin(env.type_terrain, (1, 2)).sum())
        mais = int((env.type_terrain == 2).sum())
        eau = sum(c.eau_utile for c in cams)
        perte = sum(c.eau_perdue for c in cams)
        r = (flam_p - flam) + 8.0 * (mais_p - mais) + 0.01 * n \
            + 5.0 * (sim.drones_crashes - crash_p)
        r_ind = (REW_EAU * (eau - eau_p) - REW_EAU_PERDUE * (perte - perte_p)
                 - REW_ATTENTE * attente - REW_SEC * sec)
        proxy += r
        rt[t] = r * ech
        ri[t] = r_ind * ech
        flam_p, mais_p, n_p, crash_p, eau_p, perte_p = (flam, mais, n, sim.drones_crashes,
                                                        eau, perte)
        if n == 0:
            calme += 1
            if calme >= episode.CALME_REQUIS and not departs:
                break
        else:
            calme = 0

    Gt = np.zeros(T + 2)
    Gi = np.zeros(T + 2)
    for k in range(T, 0, -1):
        Gt[k] = rt[k] + GAMMA * Gt[k + 1]
        Gi[k] = ri[k] + GAMMA * Gi[k + 1]

    items = pol_r.trace
    n = len(items)
    X = np.zeros((n, K_MAX, N_RP), np.float32)     # décisions d'attente
    XC = np.zeros((n, K_MAX, N_RC), np.float32)    # choix du camion
    XD = np.zeros((n, K_MAX, N_RD), np.float32)    # départ du lac
    M = np.zeros((n, K_MAX), bool)
    KT = np.zeros(n, np.int64)                     # 0 = attente, 1 = camion, 2 = lac
    A = np.zeros(n, np.int64)
    LP = np.zeros(n, np.float32)
    S = np.zeros((n, N_S), np.float32)
    R = np.zeros(n, np.float32)
    for i, d in enumerate(items):
        k = len(d["X"])
        kind = d.get("kind", "attente")
        if kind == "camion":
            KT[i] = 1
            XC[i, :k] = d["X"]
        elif kind == "lac":
            KT[i] = 2
            XD[i, :k] = d["X"]
        else:
            X[i, :k] = d["X"]
        M[i, :k], A[i], LP[i] = True, d["a"], d["lp"]
        S[i] = np.concatenate([d["G"], gs[min(d["t"], T)]])
        R[i] = Gt[min(d["t"], T)] + w_ind * Gi[min(d["t"], T)]
    return {"proxy": float(proxy), "X": X, "XC": XC, "XD": XD, "M": M, "KT": KT,
            "A": A, "LP": LP, "S": S, "R": R}


# ------------------------------------------------------------------
#  Workers
# ------------------------------------------------------------------
def _pol_drone(chemin):
    return PolitiqueDroneRL.charger(chemin) if chemin and os.path.exists(chemin) else None


def _cerveau(sd):
    c = CerveauRav()
    c.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()})
    return c


def _tache_rollout(arg):
    sd, drone_path, seed, base, temp, w_ind, normaliser, alea = arg
    pol_r = PolitiqueRavRL(_cerveau(sd), mode="echantillon", trace=True)
    pol_r.temp = temp
    ech = 20.0 / (base + 100.0) if normaliser else 0.02
    return rollout(pol_r, _pol_drone(drone_path), seed, ech, w_ind, alea)


def _tache_cout(arg):
    """sd None = ravitailleur en règles."""
    sd, drone_path, seed, alea = arg
    pol_r = None if sd is None else PolitiqueRavRL(_cerveau(sd))
    return episode.jouer(_pol_drone(drone_path), seed, alea_equipe=alea,
                         politique_ravitailleur=pol_r)["cout"]


def valider(pool, sd, drone_path, vs, base_val, alea=False):
    c = np.array(pool.map(_tache_cout, [(sd, drone_path, s, alea) for s in vs]))
    diff = c - np.array([base_val[s] for s in vs])
    return float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff))), float(c.mean())


# ------------------------------------------------------------------
#  PPO
# ------------------------------------------------------------------
def fusion(res):
    return {k: torch.from_numpy(np.concatenate([r[k] for r in res]))
            for k in ("X", "XC", "XD", "M", "KT", "A", "LP", "S", "R")}


def _pertes_tete(tete, rtete, X, M, Gc, A, LP, av, a):
    """Pertes PPO (politique, entropie, ancrage KL) d'une tête sur un sous-ensemble."""
    lg = tete(X, Gc, M) / a.temp
    dist = Categorical(logits=lg)
    ratio = (dist.log_prob(A) - LP).exp()
    l_pi = -torch.min(ratio * av, ratio.clamp(1 - a.clip, 1 + a.clip) * av).mean()
    ent = dist.entropy().mean()
    with torch.no_grad():
        lr_ = torch.log_softmax(rtete(X, Gc, M) / a.temp, dim=-1)
    kl = (lr_.exp() * (lr_ - torch.log_softmax(lg, dim=-1))).sum(-1).mean()
    return l_pi, ent, kl


def mise_a_jour(cerveau, ref, critique, opt, B, a):
    params = list(cerveau.parameters()) + list(critique.parameters())
    with torch.no_grad():
        adv = B["R"] - critique(B["S"])
        B["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = []
    for _ in range(a.epochs):
        n = len(B["R"])
        perm = torch.randperm(n)
        tete, rtete = cerveau.action, ref.action
        tcam, rtcam = cerveau.camion, ref.camion
        tlac, rtlac = cerveau.lac, ref.lac
        for i in range(0, n, a.minibatch):
            ix = perm[i:i + a.minibatch]
            S = B["S"][ix]
            Gc = S[:, :N_GR]
            av, A, LP, M = B["adv"][ix], B["A"][ix], B["LP"][ix], B["M"][ix]
            cam = B["KT"][ix] == 1
            lac = B["KT"][ix] == 2
            att = ~cam & ~lac
            l_pi = ent = kl = None
            for masque, t, rt, X in ((att, tete, rtete, B["X"][ix]),
                                     (cam, tcam, rtcam, B["XC"][ix]),
                                     (lac, tlac, rtlac, B["XD"][ix])):
                if not bool(masque.any()):
                    continue
                lp_, en_, kl_ = _pertes_tete(t, rt, X[masque], M[masque], Gc[masque],
                                             A[masque], LP[masque], av[masque], a)
                l_pi = lp_ if l_pi is None else l_pi + lp_
                ent = en_ if ent is None else ent + en_
                kl = kl_ if kl is None else kl + kl_
            l_v = ((critique(S) - B["R"][ix]) ** 2).mean()
            loss = l_pi + a.cv * l_v - a.entropie * ent + a.ancrage * kl
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            stats.append((float(l_pi.detach()), float(l_v.detach()),
                          float(ent.detach()), float(kl.detach())))
    return np.mean(stats, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=80)
    ap.add_argument("--episodes", type=int, default=12, help="parties par itération")
    ap.add_argument("--pool", type=int, default=200, help="seeds d'entraînement")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropie", type=float, default=0.01)
    ap.add_argument("--cv", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=2.0, help="température d'exploration")
    ap.add_argument("--ancrage", type=float, default=0.03, help="poids du KL vers le modèle imité")
    ap.add_argument("--w-ind", type=float, default=0.5)
    ap.add_argument("--pas-normaliser", action="store_true")
    ap.add_argument("--equipe-alea", action="store_true", help="équipes de tailles variées")
    ap.add_argument("--val-seeds", type=int, default=60)
    ap.add_argument("--val-periode", type=int, default=5)
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--depart", default="rl/modeles/rav_im.pt")
    ap.add_argument("--sortie", default="rl/modeles/rav_ppo.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.graine)
    rng = np.random.default_rng(a.graine)
    cerveau = CerveauRav()
    brut = torch.load(a.depart, map_location="cpu")
    cerveau.load_state_dict(brut.get("etat", brut) if isinstance(brut, dict) else brut,
                            strict=False)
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
        w.writerow(["it", "proxy_train", "n_decisions", "loss_pi", "loss_v", "entropie",
                    "kl", "val_diff", "val_se", "secondes"])
        base_tr = bases(pool, pool_seeds, a.drone, a.equipe_alea)
        base_val = bases(pool, vs, a.drone, a.equipe_alea)

        d0, se0, _ = valider(pool, etat(), a.drone, vs, base_val, a.equipe_alea)
        print(f"départ (modèle imité) : différence vs règles {d0:+.1f} ± {se0:.1f}")
        meilleur = d0
        PolitiqueRavRL(cerveau).sauver(a.sortie)

        for it in range(1, a.iterations + 1):
            t0 = time.time()
            sd = etat()
            seeds = rng.choice(pool_seeds, a.episodes, replace=False)
            res = pool.map(_tache_rollout, [
                (sd, a.drone, int(s), base_tr[int(s)], a.temp, a.w_ind,
                 not a.pas_normaliser, a.equipe_alea) for s in seeds])
            data = fusion(res)
            l_pi, l_v, ent, kl = mise_a_jour(cerveau, ref, critique, opt, data, a)
            proxy = float(np.mean([r["proxy"] for r in res]))
            nd = int(sum(len(r["A"]) for r in res))
            vd = vse = ""
            if it % a.val_periode == 0:
                vd, vse, _ = valider(pool, etat(), a.drone, vs, base_val, a.equipe_alea)
                if vd < meilleur:
                    meilleur = vd
                    PolitiqueRavRL(cerveau).sauver(a.sortie)
                    vd_txt = f"{vd:+.1f} ± {vse:.1f}  <- sauvegardé"
                else:
                    vd_txt = f"{vd:+.1f} ± {vse:.1f}"
            w.writerow([it, round(proxy, 1), nd, round(l_pi, 4), round(l_v, 4),
                        round(ent, 3), round(kl, 4), vd if vd == "" else round(vd, 2),
                        vse if vse == "" else round(vse, 2), round(time.time() - t0, 1)])
            f.flush()
            print(f"it {it:3d} | proxy {proxy:7.1f} | décisions {nd:5d} | ent {ent:.2f} "
                  f"| kl {kl:.3f}" + (f" | val vs règles {vd_txt}" if vd != "" else ""))


if __name__ == "__main__":
    main()