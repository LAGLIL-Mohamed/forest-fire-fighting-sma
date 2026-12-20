"""Observation de l'Évaluateur pour le prédicteur de feu : uniquement ce qu'il SAIT.

Carte connue dès le départ : relief, terrain de base (forêt, maisons, eau).
Reçu des drones par le bus : feu (intensité, âge), humidité observée (et son âge),
terrain observé (cendre), vent, pluie.

Canaux (N_CANAUX, T, T), tous dans [0, 1] sauf le vent (signé) :
   0 intensité du feu connue / 100        8 humidité connue (0 si inconnue)
   1 âge de l'info feu (0 = frais)        9 humidité connue (masque)
   2 feu connu (masque)                  10 âge de l'humidité (1 = inconnue/vieille)
   3 maisons                             11 vent x * force
   4 forêt                               12 vent y * force
   5 eau                                 13 pluie
   6 cendre                              14 intensité il y a ~3 ticks
   7 relief (altitude)                   15 intensité il y a ~6 ticks

À appeler juste après evaluateur.etape(), à un tick multiple de PERIODE_ENVOI (3) :
l'historique (canaux 14-15) est alors aligné avec celui de l'entraînement.
"""
import numpy as np

import config as C

N_CANAUX = 16
AGE_HUMIDITE_MAX = 50.0


def observation(ev):
    T = ev.altitude.shape[0]
    ttl = float(C.EVAL["TTL_ZONE"])
    X = np.zeros((N_CANAUX, T, T), np.float32)

    for (x, y), z in ev.zones_prioritaires.items():
        X[0, y, x] = z["intensite"] / 100.0
        X[1, y, x] = min((ev.tick - z["vu"]) / ttl, 1.0)
    X[2] = X[0] > 0

    ter = ev.terrain
    X[3] = ter == 2
    X[4] = ter == 1
    X[5] = ter == 3
    X[6] = ter == 0
    X[7] = ev.altitude

    connue = ~np.isnan(ev.humidite)
    X[8] = np.where(connue, ev.humidite, 0.0)
    X[9] = connue
    X[10] = np.where(connue, np.minimum((ev.tick - ev.hum_vu) / AGE_HUMIDITE_MAX, 1.0), 1.0)

    (vx, vy), force = ev.vent
    X[11] = vx * force
    X[12] = vy * force
    X[13] = 1.0 if ev.pluie else 0.0

    hist = list(ev.hist_int)
    for canal, j in ((14, -2), (15, -3)):
        if len(hist) >= -j:
            X[canal] = hist[j] / 100.0
    return X
