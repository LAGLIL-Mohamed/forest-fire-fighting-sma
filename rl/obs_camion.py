"""Observation brute d'un camion : sa perception locale, les claims des autres camions
(bus), le foyer reçu du Chef, son eau et les distances aux sources.

Deux décisions :
  - cible : quelle case du foyer attaquer           -> desc_cibles (N_CC descripteurs)
  - eau   : continuer / base / lac / ravitailleur   -> desc_eau    (N_EAU descripteurs)
"""
import numpy as np

from agents import camion as _cam
from agents.navigation import cheb

N_GC = 9
N_CC = 13
N_EAU = 6
OPTIONS_EAU = ("continuer", "base", "lac", "ravitailleur")


def _pts(cles):
    return np.array(list(cles), dtype=float).reshape(-1, 2)


def _dmin(P, Q, cap):
    if len(Q) == 0:
        return np.full(len(P), float(cap))
    D = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
    return np.minimum(D.min(1), cap)


def contexte(cam):
    T = float(cam.taille)
    fid = cam.foyer["id"] if cam.foyer else None
    ncouv = (sum(1 for e in cam.couverts.get(fid, {}).values() if e > cam.tick)
             if fid is not None else 0)
    pos = (cam.x, cam.y)
    dbase = cheb(pos, cam.base_position) / T
    dlac = cheb(pos, cam.lac_position) / T if cam.lac_position is not None else 1.0
    return np.array([cam.eau / cam.capacite_max, 1.0 if cam.autonome else 0.0,
                     min(len(cam.feux_connus), 50) / 50.0, min(ncouv, 4) / 4.0,
                     cam.x / T, cam.y / T, dbase, dlac, min(cam.tick, 300) / 300.0],
                    dtype=np.float32)


def desc_cibles(cam, cands):
    T = float(cam.taille)
    P = np.array(cands, dtype=float)
    rel = P - np.array([cam.x, cam.y], dtype=float)
    cheb_d = np.maximum(np.abs(rel[:, 0]), np.abs(rel[:, 1]))

    claims = [k for k in cam.claims_autres if cam._revendiquee(k)]       # messages du bus
    dcl = _dmin(P, _pts(claims), T)
    maisons = [k for k, t in cam.memoire.terrain.items() if t == 2]
    dm = _dmin(P, _pts(maisons), T)

    ref = cam.derniere_case
    if ref is not None:
        dref = np.minimum(np.maximum(np.abs(P[:, 0] - ref[0]), np.abs(P[:, 1] - ref[1]))
                          / _cam.RAYON_ENCHAINE, 1.5)
    else:
        dref = np.zeros(len(P))
    centre = cam.foyer.get("centre") if cam.foyer else None
    if centre is not None:
        dcentre = np.hypot(P[:, 0] - centre[0], P[:, 1] - centre[1]) / T
    else:
        dcentre = np.zeros(len(P))
    bx, by = cam.base_position
    dbase = np.hypot(P[:, 0] - bx, P[:, 1] - by) / T

    feux = cam.feux_connus
    vf = [sum(1 for n in cam._voisins8(k) if n in feux) / 8.0 for k in cands]
    vc = [sum(1 for n in cam._voisins8(k) if cam._revendiquee(n)) / 8.0 for k in cands]
    bord = [1.0 if cam._est_bord(k) else 0.0 for k in cands]
    age = [min((cam.tick - feux.get(k, cam.tick)) / float(_cam.AGE_FEU_CONNU), 1.0)
           for k in cands]
    maison = [1.0 if cam.memoire.terrain.get(k) == 2 else 0.0 for k in cands]

    X = np.stack([rel[:, 0] / T, rel[:, 1] / T, cheb_d / T, bord, vf, vc, dcl / T,
                  dref, age, dm / T, maison, dcentre, dbase], axis=1)
    return X.astype(np.float32)


def desc_eau(cam, opts):
    T = float(cam.taille)
    pos = (cam.x, cam.y)
    manque = cam.capacite_max - cam.eau
    rows = []
    for o in opts:
        oh = [1.0 if o == k else 0.0 for k in OPTIONS_EAU]
        if o == "base":
            d = cheb(pos, cam.base_position)
            t = d + manque / _cam.TAUX_BASE
        elif o == "lac":
            d = cheb(pos, cam.lac_position)
            t = max(0, d - 3) + manque / _cam.TAUX_LAC
        elif o == "ravitailleur":
            d, t = 0.0, float(_cam.DELAI_ATTENTE_EAU)
        else:
            d, t = 0.0, 0.0
        rows.append(oh + [d / T, min(t, 100.0) / 50.0])
    return np.array(rows, dtype=np.float32)
