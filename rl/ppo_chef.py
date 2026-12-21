"""PPO du Chef : tête « appel d'offres » (lancer ou non, combien de camions) sur le RÉSULTAT des parties.
Départ : Chef imité (rl/modeles/chef_cfp_im.pt) ; ancrage KL vers lui. L'acceptation des offres reste celle
du modèle imité (seulement ~3 choix par partie : trop peu de signal). Drones, camions, Évaluateur : règles.

  python -m rl.ppo_chef --iterations 100 --episodes 24
À lancer depuis la racine du projet, après rl.imitation_chef_cfp.

Décision = un tick : pour chaque foyer candidat, lancer (Bernoulli) et combien de camions (catégorielle).
Récompense = coût d'équipe par tick, mis à l'échelle par la difficulté de la seed. Critique centralisée.
Seeds : entraînement 850000+, validation 16000000+, test final ailleurs (ex. 17000000+).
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
import torch.nn.functional as Fn

import config as C
from simulation import Simulation
from rl import episode
from rl.agent_chef import PolitiqueChef
from rl.agent_drone import PolitiqueDroneRL
from rl.cerveau_chef import CerveauChef
from rl.obs_chef import N_DF, N_GG, K_F
from rl.ppo_camion import bases

N_GLOB = 7
GAMMA = 0.98


class Critique(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_GG + N_GLOB + N_DF, 64), nn.Tanh(),
                                 nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, s):
        return self.net(s).squeeze(-1)


def _init():
    torch.set_num_threads(1)


def _pol_drone(chemin):
    return PolitiqueDroneRL.charger(chemin) if chemin and os.path.exists(chemin) else None


def _cerveau(sd):
    c = CerveauChef()
    c.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()})
    return c


# ------------------------------------------------------------------ lois (stables, sans inf)
def _ls(x):
    return Fn.logsigmoid(x)


def log_probs(o, AL, AN, temp):
    """o (B,K,5) -> log-proba par foyer (B,K) de (lancer, nombre si lancé)."""
    lb = o[..., 0] / temp
    lc = Fn.log_softmax(o[..., 1:5] / temp, -1)
    lp_l = AL * _ls(lb) + (1 - AL) * _ls(-lb)
    return lp_l + AL * lc.gather(-1, AN[..., None]).squeeze(-1)


def entropie_kl(o, ro, temp):
    lb, rb = o[..., 0] / temp, ro[..., 0] / temp
    p = torch.sigmoid(lb)
    ent_b = -(p * _ls(lb) + (1 - p) * _ls(-lb))
    kl_b = p * (_ls(lb) - _ls(rb)) + (1 - p) * (_ls(-lb) - _ls(-rb))
    a = Fn.log_softmax(o[..., 1:5] / temp, -1)
    b = Fn.log_softmax(ro[..., 1:5] / temp, -1)
    ent_c = -(a.exp() * a).sum(-1)
    kl_c = (a.exp() * (a - b)).sum(-1)
    return ent_b + ent_c, kl_b + kl_c


# ------------------------------------------------------------------ une partie
def rollout(pol, pol_d, seed, ech, alea, max_ticks=episode.MAX_TICKS):
    sc = episode.tirer_scenario(seed, alea)
    C.SCENARIOS["_train"] = sc["foyers"]
    sim = Simulation(equipe=sc["equipe"], scenario="_train", difficulte=sc["difficulte"],
                     seed=seed, politique_drone=pol_d, politique_chef=pol)
    sim.feux_auto_periode = 0
    sim.definir_vent(sc["vent"])
    env = sim.env
    if env.feu_intensite.sum() == 0:
        env.ajouter_foyer(10, 10, 3)

    departs = sorted(sc["departs_tardifs"])
    flam0 = max(1, int(env.flammable_initial))
    mais0 = max(1, int(env.maisons_initial))
    rt = np.zeros(max_ticks + 2)
    gs = np.zeros((max_ticks + 2, N_GLOB), np.float32)
    flam_p = int(np.isin(env.type_terrain, (1, 2)).sum())
    mais_p = int((env.type_terrain == 2).sum())
    n_p = int((env.feu_intensite > 0).sum())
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
        rt[t] = -r * ech
        flam_p, mais_p, n_p, crash_p = flam, mais, n, sim.drones_crashes
        if n == 0 and calme >= episode.CALME_REQUIS and not departs:
            break

    Gt = np.zeros(T + 3)
    for k in range(T, 0, -1):
        Gt[k] = rt[k] + GAMMA * Gt[k + 1]
    tr = [d for d in pol.trace if d["kind"] == "cfp"]
    out = {"proxy": float(proxy), "n": len(tr)}
    if tr:
        N = len(tr)
        X = np.zeros((N, K_F, N_DF), np.float32)
        M = np.zeros((N, K_F), bool)
        AL = np.zeros((N, K_F), np.float32)
        AN = np.zeros((N, K_F), np.int64)
        for i, d in enumerate(tr):
            k = len(d["X"])
            X[i, :k], M[i, :k], AL[i, :k], AN[i, :k] = d["X"], True, d["a_lancer"], d["a_n"]
        ts = [min(d["t"], T) for d in tr]
        out.update(X=X, M=M, AL=AL, AN=AN,
                   G=np.stack([d["G"] for d in tr]).astype(np.float32),
                   LP=np.array([d["lp"] for d in tr], np.float32),
                   GS=gs[ts], R=np.array([Gt[t] for t in ts], np.float32))
    return out


def _tache_rollout(arg):
    sd, drone, seed, base, temp, alea = arg
    pol = PolitiqueChef(_cerveau(sd), mode="echantillon", trace=True)
    pol.temp = temp
    return rollout(pol, _pol_drone(drone), seed, 20.0 / (base + 100.0), alea)


def _tache_cout(arg):
    sd, drone, seed, alea = arg
    pol = PolitiqueChef(_cerveau(sd), mode="appris")
    return episode.jouer(_pol_drone(drone), seed, alea_equipe=alea, politique_chef=pol)["cout"]


def valider(pool, sd, drone, vs, base_val, alea):
    c = np.array(pool.map(_tache_cout, [(sd, drone, s, alea) for s in vs]))
    diff = c - np.array([base_val[s] for s in vs])
    return float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff)))


# ------------------------------------------------------------------ PPO
def mise_a_jour(net, ref, critique, opt, B, a):
    params = list(net.cfp.parameters()) + list(critique.parameters())
    Mf = B["M"].float()
    Xm = (B["X"] * Mf[..., None]).sum(1) / Mf.sum(1, keepdim=True)
    S = torch.cat([B["G"], B["GS"], Xm], 1)
    with torch.no_grad():
        adv = B["R"] - critique(S)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = len(B["R"])
    stats = []
    for _ in range(a.epochs):
        perm = torch.randperm(n)
        for i in range(0, n, a.minibatch):
            ix = perm[i:i + a.minibatch]
            X, M, G = B["X"][ix], B["M"][ix], B["G"][ix]
            mf = Mf[ix]
            o = net.cfp(X, G, M)
            with torch.no_grad():
                ro = ref.cfp(X, G, M)
            lp = (log_probs(o, B["AL"][ix], B["AN"][ix], a.temp) * mf).sum(1)
            ratio = (lp - B["LP"][ix]).exp()
            l_pi = -torch.min(ratio * adv[ix], ratio.clamp(1 - a.clip, 1 + a.clip) * adv[ix]).mean()
            l_v = ((critique(S[ix]) - B["R"][ix]) ** 2).mean()
            ent, kl = entropie_kl(o, ro, a.temp)
            ent = ((ent * mf).sum(1) / mf.sum(1)).mean()
            kl = ((kl * mf).sum(1) / mf.sum(1)).mean()
            loss = l_pi + a.cv * l_v - a.entropie * ent + a.ancrage * kl
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            stats.append((l_pi.item(), l_v.item(), ent.item(), kl.item()))
    return np.mean(stats, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=24, help="parties par itération")
    ap.add_argument("--pool", type=int, default=200, help="seeds d'entraînement")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropie", type=float, default=0.01)
    ap.add_argument("--cv", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=3.0, help="température d'exploration")
    ap.add_argument("--ancrage", type=float, default=0.05, help="poids du KL vers le modèle imité")
    ap.add_argument("--pas-alea", action="store_true", help="équipes de taille fixe")
    ap.add_argument("--difficiles", action="store_true", help="seeds où les règles perdent le plus")
    ap.add_argument("--val-seeds", type=int, default=60)
    ap.add_argument("--val-periode", type=int, default=5)
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--depart", default="rl/modeles/chef_cfp_im.pt")
    ap.add_argument("--sortie", default="rl/modeles/chef_ppo.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()
    alea = not a.pas_alea

    torch.manual_seed(a.graine)
    rng = np.random.default_rng(a.graine)
    pol0 = PolitiqueChef.charger(a.depart)
    net = pol0.cerveau
    for p in net.parameters():
        p.requires_grad_(False)
    for p in net.cfp.parameters():
        p.requires_grad_(True)
    ref = copy.deepcopy(net)
    for p in ref.parameters():
        p.requires_grad_(False)
    critique = Critique()
    opt = torch.optim.Adam(list(net.cfp.parameters()) + list(critique.parameters()), lr=a.lr)

    pool_seeds = list(range(850_000, 850_000 + a.pool))
    vs = [16_000_000 + i for i in range(a.val_seeds)]
    log = os.path.splitext(a.sortie)[0] + "_log.csv"
    dernier = os.path.splitext(a.sortie)[0] + "_dernier.pt"
    os.makedirs(os.path.dirname(a.sortie) or ".", exist_ok=True)

    def etat():
        return {k: v.numpy().copy() for k, v in net.state_dict().items()}

    def sauver(chemin):
        PolitiqueChef(net, offres_actif=pol0.offres_actif, cfp_actif=True).sauver(chemin)

    with Pool(a.processus, initializer=_init) as pool, \
            open(log, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["it", "proxy_train", "decisions", "loss_pi", "loss_v", "entropie", "kl",
                    "val_diff", "val_se", "secondes"])
        base_tr = bases(pool, pool_seeds, a.drone, alea)
        base_val = bases(pool, vs, a.drone, alea)
        tirables = pool_seeds
        if a.difficiles:
            med = np.median([base_tr[s] for s in pool_seeds])
            tirables = [s for s in pool_seeds if base_tr[s] >= med]

        d0, se0 = valider(pool, etat(), a.drone, vs, base_val, alea)
        print(f"départ (Chef imité) : différence vs règles {d0:+.1f} ± {se0:.1f}")
        meilleur = d0
        sauver(a.sortie)

        for it in range(1, a.iterations + 1):
            t0 = time.time()
            sd = etat()
            seeds = rng.choice(tirables, a.episodes, replace=False)
            res = pool.map(_tache_rollout, [
                (sd, a.drone, int(s), base_tr[int(s)], a.temp, alea) for s in seeds])
            res_d = [r for r in res if r["n"] > 0]
            if not res_d:
                continue
            B = {k: torch.from_numpy(np.concatenate([r[k] for r in res_d]))
                 for k in ("X", "M", "AL", "AN", "G", "LP", "GS", "R")}
            net.train()
            l_pi, l_v, ent, kl = mise_a_jour(net, ref, critique, opt, B, a)
            net.eval()
            proxy = float(np.mean([r["proxy"] for r in res]))
            vd = vse = ""
            txt = ""
            if it % a.val_periode == 0:
                vd, vse = valider(pool, etat(), a.drone, vs, base_val, alea)
                txt = f" | val vs règles {vd:+.1f} ± {vse:.1f}"
                if vd < meilleur:
                    meilleur = vd
                    sauver(a.sortie)
                    txt += "  <- sauvegardé"
            sauver(dernier)
            w.writerow([it, round(proxy, 1), len(B["R"]), round(l_pi, 4), round(l_v, 4),
                        round(ent, 3), round(kl, 4), vd if vd == "" else round(vd, 2),
                        vse if vse == "" else round(vse, 2), round(time.time() - t0, 1)])
            f.flush()
            print(f"it {it:3d} | proxy {proxy:7.1f} | décisions {len(B['R'])} | ent {ent:.2f} "
                  f"| kl {kl:.3f}" + txt)


if __name__ == "__main__":
    main()
