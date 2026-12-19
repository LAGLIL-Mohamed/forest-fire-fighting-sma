"""Observation brute d'un drone : ce qu'il perçoit (carte mémoire, vent, claims des autres)
et son état. Aucun score métier (risque, prédiction) : le réseau apprend lui-même quoi en faire.

Deux décisions :
  - couverture  : choisir une case du front de feu      -> desc_cibles  (N_C descripteurs)
  - exploration : choisir un point de passage            -> desc_explo   (N_E descripteurs)
Les messages du bus entrent via les claims des autres drones (claims_autres, explo_autres).
"""
import numpy as np

from agents.drone import DUREE_QUADRANT

N_G = 7          # contexte du drone
N_C = 14         # descripteurs d'une cible de couverture
N_E = 9          # descripteurs d'un point d'exploration
K_MAX = 64       # candidats max par décision


def _proches(P, Q, cap, rayon):
    """Pour chaque point de P : distance au plus proche point de Q (plafonnée) et
    nombre de points de Q dans le rayon."""
    if len(Q) == 0:
        z = np.zeros(len(P))
        return z + cap, z
    D = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
    return np.minimum(D.min(1), cap), (D <= rayon).sum(1)


def _pts(cles):
    return np.array(list(cles), dtype=float).reshape(-1, 2)


def _maisons(d):
    m = np.argwhere(d.carte.terrain_connu == 2)          # (y, x)
    return m[:, ::-1].astype(float)


def contexte(d):
    (vx, vy), force = d.vent
    return np.array([d.batterie / 100.0, vx * force, vy * force,
                     d.x / d.taille, d.y / d.taille,
                     min(len(d.claims_autres), 10) / 10.0,
                     min(d.tick, 300) / 300.0], dtype=np.float32)


def desc_cibles(d, cands):
    T = float(d.taille)
    P = np.array(cands, dtype=float)
    rel = P - np.array([d.x, d.y], dtype=float)
    dist = np.hypot(rel[:, 0], rel[:, 1])
    xs, ys = P[:, 0].astype(int), P[:, 1].astype(int)
    car = d.carte

    age = np.minimum(d.tick - car.derniere_visite[ys, xs], 50) / 50.0
    feu = np.pad((car.feu_connu > 0).astype(float), 1)
    n = d.taille
    voisins = sum(feu[1 + dy:1 + dy + n, 1 + dx:1 + dx + n]
                  for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                  if (dx, dy) != (0, 0))[ys, xs] / 8.0

    dc, nc = _proches(P, _pts(d.claims_autres), T, 5)       # claims des autres drones
    dm, _ = _proches(P, _maisons(d), T, 3)                  # maisons connues
    (vx, vy), force = d.vent
    vent = force * (vx * rel[:, 0] + vy * rel[:, 1]) / np.maximum(dist, 1.0)
    bx, by = d.base_position
    dbase = np.hypot(P[:, 0] - bx, P[:, 1] - by)

    X = np.stack([
        rel[:, 0] / T, rel[:, 1] / T, dist / T, age,
        np.array([d.front_connu.get(c, 0.0) for c in cands]) / 100.0,
        np.array([c in d._bord for c in cands], dtype=float),
        voisins, dc / T, np.minimum(nc, 5) / 5.0, dm / T, vent,
        np.array([c in d.cibles_recentes for c in cands], dtype=float),
        np.array([c in d.orphelins for c in cands], dtype=float),
        dbase / T], axis=1)
    return X.astype(np.float32)


def desc_explo(d, cands):
    T = float(d.taille)
    P = np.array(cands, dtype=float)
    rel = P - np.array([d.x, d.y], dtype=float)
    cheb = np.maximum(np.abs(rel[:, 0]), np.abs(rel[:, 1]))
    ages = d._ages_waypoints()
    age = np.array([ages[w] for w in cands]) / 200.0
    da, na = _proches(P, _pts(d.explo_autres), T, 8)        # zones visées par les autres
    dm, _ = _proches(P, _maisons(d), T, 3)
    q = d.quadrant_centre
    gate = 1.0 if (d.utiliser_quadrant and d.tick < DUREE_QUADRANT) else 0.0
    quad = np.hypot(P[:, 0] - q[0], P[:, 1] - q[1]) / T * gate
    bx, by = d.base_position
    dbase = np.hypot(P[:, 0] - bx, P[:, 1] - by)

    X = np.stack([rel[:, 0] / T, rel[:, 1] / T, cheb / T, age, da / T,
                  np.minimum(na, 5) / 5.0, dm / T, quad, dbase / T], axis=1)
    return X.astype(np.float32)
