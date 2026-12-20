"""PPO de l'Évaluateur : les têtes de décision (score, besoin, alerte) apprennent sur le RÉSULTAT des parties.
Le prédicteur de feu (CNN) reste gelé ; drones et camions en règles ; Chef en règles.
Départ : le modèle imité (rl/modeles/evaluateur_foyers.pt) ; ancrage KL pour ne pas s'en éloigner.

  python -m rl.ppo_evaluateur --iterations 100 --episodes 24
À lancer depuis la racine du projet, après rl.imitation_evaluateur.

Décision = un foyer à un envoi : besoin (4 choix), alerte (oui/non), log-score (gaussienne).
Le risque reste celui du modèle imité (non entraîné ici).
Récompense = coût d'équipe par tick (maisons, cases brûlées, feu, ignorance), mise à l'échelle par la
difficulté de la seed. Critique centralisée (voit l'état global, seulement à l'entraînement).
Seeds : entraînement 800000+, validation 11000000+, test final à choisir ailleurs (ex. 12000000+).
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
from torch.distributions import kl_divergence

import config as C
from simulation import Simulation
from rl import episode
from rl.agent_drone import PolitiqueDroneRL
from rl.agent_evaluateur import PolitiqueEvaluateur
from rl.cerveau_evaluateur import PredicteurFeu
from rl.cerveau_foyers import TetesFoyer, lois, log_prob
from rl.ppo_camion import bases

N_GLOB = 7
GAMMA = 0.98


class Critique(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in + N_GLOB, 64), nn.Tanh(),
                                 nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, s):
        return self.net(s).squeeze(-1)


def _tetes(sd, d_in, h):
    t = TetesFoyer(d_in, h)
    t.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()})
    return t


def _pol_drone(chemin):
    return PolitiqueDroneRL.charger(chemin) if chemin and os.path.exists(chemin) else None


def _init():
    torch.set_num_threads(1)


# ------------------------------------------------------------------
def rollout(pol, pol_d, seed, ech, alea, max_ticks=episode.MAX_TICKS):
    sc = episode.tirer_scenario(seed, alea)
    C.SCENARIOS["_train"] = sc["foyers"]
    sim = Simulation(equipe=sc["equipe"], scenario="_train", difficulte=sc["difficulte"],
                     seed=seed, politique_drone=pol_d, cerveau_eval=pol)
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
    tr = pol.trace
    out = {"proxy": float(proxy), "n": len(tr)}
    if tr:
        ts = [min(d["t"], T) for d in tr]
        out.update(D=np.stack([d["d"] for d in tr]).astype(np.float32),
                   B=np.array([d["b"] for d in tr], np.int64),
                   A=np.array([d["a"] for d in tr], np.float32),
                   SL=np.array([d["sl"] for d in tr], np.float32),
                   LP=np.array([d["lp"] for d in tr], np.float32),
                   G=gs[ts], R=np.array([Gt[t] for t in ts], np.float32))
    return out


def _tache_rollout(arg):
    sd, d_in, h, pred, drone, seed, base, temp, sigma, alea = arg
    pol = PolitiqueEvaluateur(PredicteurFeu.charger(pred), _tetes(sd, d_in, h),
                              mode="echantillon", trace=True)
    pol.temp, pol.sigma_score = temp, sigma
    return rollout(pol, _pol_drone(drone), seed, 20.0 / (base + 100.0), alea)


def _tache_cout(arg):
    sd, d_in, h, pred, drone, seed, alea = arg
    pol = PolitiqueEvaluateur(PredicteurFeu.charger(pred), _tetes(sd, d_in, h), mode="appris")
    return episode.jouer(_pol_drone(drone), seed, alea_equipe=alea, cerveau_eval=pol)["cout"]


def valider(pool, sd, d_in, h, pred, drone, vs, base_val, alea):
    c = np.array(pool.map(_tache_cout, [(sd, d_in, h, pred, drone, s, alea) for s in vs]))
    diff = c - np.array([base_val[s] for s in vs])
    return float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff)))


# ------------------------------------------------------------------
def mise_a_jour(tetes, ref, critique, opt, B, a):
    params = list(tetes.parameters()) + list(critique.parameters())
    n = len(B["R"])
    with torch.no_grad():
        S = torch.cat([(B["D"] - tetes.mu) / tetes.sigma, B["G"]], 1)
        adv = B["R"] - critique(S)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = []
    for _ in range(a.epochs):
        perm = torch.randperm(n)
        for i in range(0, n, a.minibatch):
            ix = perm[i:i + a.minibatch]
            o = tetes(B["D"][ix])
            lp = log_prob(o, B["B"][ix], B["A"][ix], B["SL"][ix], a.temp, a.sigma_score)
            ratio = (lp - B["LP"][ix]).exp()
            l_pi = -torch.min(ratio * adv[ix], ratio.clamp(1 - a.clip, 1 + a.clip) * adv[ix]).mean()
            l_v = ((critique(S[ix]) - B["R"][ix]) ** 2).mean()
            db, da, ds = lois(o, a.temp, a.sigma_score)
            ent = db.entropy().mean() + da.entropy().mean()
            with torch.no_grad():
                rb, ra, rs = lois(ref(B["D"][ix]), a.temp, a.sigma_score)
            kl = (kl_divergence(db, rb) + kl_divergence(da, ra) + kl_divergence(ds, rs)).mean()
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
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropie", type=float, default=0.01)
    ap.add_argument("--cv", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=2.0, help="température d'exploration")
    ap.add_argument("--sigma-score", type=float, default=0.25, help="bruit sur le log-score")
    ap.add_argument("--ancrage", type=float, default=0.05, help="poids du KL vers le modèle imité")
    ap.add_argument("--pas-alea", action="store_true", help="équipes de taille fixe")
    ap.add_argument("--difficiles", action="store_true", help="seeds où les règles perdent le plus")
    ap.add_argument("--val-seeds", type=int, default=60)
    ap.add_argument("--val-periode", type=int, default=5)
    ap.add_argument("--predicteur", default="rl/modeles/evaluateur_cnn.pt")
    ap.add_argument("--drone", default="rl/modeles/drone_im.pt")
    ap.add_argument("--depart", default="rl/modeles/evaluateur_foyers.pt")
    ap.add_argument("--sortie", default="rl/modeles/evaluateur_ppo.pt")
    ap.add_argument("--processus", type=int, default=max(1, min(3, cpu_count() - 1)))
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()
    alea = not a.pas_alea

    torch.manual_seed(a.graine)
    rng = np.random.default_rng(a.graine)
    d = torch.load(a.depart, map_location="cpu")
    d_in, h = d["d_in"], d["h"]
    tetes = TetesFoyer(d_in, h)
    tetes.load_state_dict(d["etat"])
    ref = copy.deepcopy(tetes)
    for p in ref.parameters():
        p.requires_grad_(False)
    critique = Critique(d_in)
    opt = torch.optim.Adam(list(tetes.parameters()) + list(critique.parameters()), lr=a.lr)

    pool_seeds = list(range(800_000, 800_000 + a.pool))
    vs = [11_000_000 + i for i in range(a.val_seeds)]
    log = os.path.splitext(a.sortie)[0] + "_log.csv"
    dernier = os.path.splitext(a.sortie)[0] + "_dernier.pt"
    os.makedirs(os.path.dirname(a.sortie) or ".", exist_ok=True)

    def etat():
        return {k: v.numpy().copy() for k, v in tetes.state_dict().items()}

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

        d0, se0 = valider(pool, etat(), d_in, h, a.predicteur, a.drone, vs, base_val, alea)
        print(f"départ (modèle imité) : différence vs règles {d0:+.1f} ± {se0:.1f}")
        meilleur = d0
        PolitiqueEvaluateur.sauver_tetes(tetes, a.sortie)

        for it in range(1, a.iterations + 1):
            t0 = time.time()
            sd = etat()
            seeds = rng.choice(tirables, a.episodes, replace=False)
            res = pool.map(_tache_rollout, [
                (sd, d_in, h, a.predicteur, a.drone, int(s), base_tr[int(s)], a.temp,
                 a.sigma_score, alea) for s in seeds])
            res_d = [r for r in res if r["n"] > 0]
            if not res_d:
                continue
            B = {k: torch.from_numpy(np.concatenate([r[k] for r in res_d]))
                 for k in ("D", "B", "A", "SL", "LP", "G", "R")}
            l_pi, l_v, ent, kl = mise_a_jour(tetes, ref, critique, opt, B, a)
            proxy = float(np.mean([r["proxy"] for r in res]))
            vd = vse = ""
            txt = ""
            if it % a.val_periode == 0:
                vd, vse = valider(pool, etat(), d_in, h, a.predicteur, a.drone, vs, base_val, alea)
                txt = f" | val vs règles {vd:+.1f} ± {vse:.1f}"
                if vd < meilleur:
                    meilleur = vd
                    PolitiqueEvaluateur.sauver_tetes(tetes, a.sortie)
                    txt += "  <- sauvegardé"
            PolitiqueEvaluateur.sauver_tetes(tetes, dernier)
            w.writerow([it, round(proxy, 1), len(B["R"]), round(l_pi, 4), round(l_v, 4),
                        round(ent, 3), round(kl, 4), vd if vd == "" else round(vd, 2),
                        vse if vse == "" else round(vse, 2), round(time.time() - t0, 1)])
            f.flush()
            print(f"it {it:3d} | proxy {proxy:7.1f} | décisions {len(B['R'])} | ent {ent:.2f} "
                  f"| kl {kl:.3f}" + txt)


if __name__ == "__main__":
    main()
