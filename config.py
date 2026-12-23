"""Paramètres centraux de la simulation."""

# ---------- Carte ----------
TAILLE      = 30
TAILLE_CASE = 20
BASE_POS    = (15, 15)
LAC_POS     = (7, 22)

# ---------- Équipe ----------
EQUIPE_INITIALE = {"drones": 4, "camions": 3, "ravitailleurs": 1}
LIMITES = {
    "drones":        (0, 12),
    "camions":       (0, 10),
    "ravitailleurs": (0, 4),
}

# ---------- Temps ----------
FEU_TICKS_PAR_MAJ = 1
DELAIS_MS         = [600, 300, 150, 60, 20]
LABELS_VITESSE    = ["x0.5", "x1", "x2", "x5", "x15"]
VITESSE_INITIALE  = 1
LOG_PERIODE       = 10

# ---------- Difficulté ----------
DIFFICULTES = {
    "Facile":    {"vent_force": 0.2, "humidite": 0.45, "propagation": 0.5, "feux_auto": 0},
    "Normal":    {"vent_force": 0.4, "humidite": 0.28, "propagation": 0.8, "feux_auto": 0},
    "Difficile": {"vent_force": 0.65, "humidite": 0.14, "propagation": 1.3, "feux_auto": 90},
    "Extrême":   {"vent_force": 0.85, "humidite": 0.08, "propagation": 2.0, "feux_auto": 45},
}
FEUX_AUTO_CHOIX = [0, 120, 90, 60, 45, 30, 15]

# ---------- Scénarios : liste de foyers (x, y, côté) ----------
SCENARIOS = {
    "Un foyer":     [(10, 10, 3)],
    "3 foyers":     [(8, 8, 2), (24, 12, 2), (12, 25, 2)],
    "Près maisons": [(17, 6, 3)],
    "Sans feu":     [],
}

# ================================================================
#  Paramètres réglables des agents (E8, C8, R6)
# ================================================================
EVAL = {
    "SCORE_MAISON": 100.0, "SCORE_FORET": 10.0,
    "POIDS_INTENSITE": 0.2, "POIDS_TAILLE": 0.5,
    "POIDS_MAISONS_FEU": 10.0,      # maisons en feu supplémentaires dans un foyer
    "POIDS_MENACE": 40.0,           # risque pour les maisons (distance + vent)
    "POIDS_CROISSANCE": 15.0,       # foyer qui grossit
    "MENACE_BASE": 0.4,             # part du risque indépendante du vent
    "RAYON_MENACE": 10,
    "TTL_ZONE": 30, "DELAI_IGNORE_ETEINT": 8, "PERIODE_ENVOI": 3,
    "MAX_FOYERS": 20, "MAX_CASES_PAR_FOYER": 120,
    "CONFIANCE_MIN": 0.3,           # plancher du facteur de confiance (âge de l'info)
    "DEGATS_PAR_TICK": 20.0, "HORIZON_EXTINCTION": 15, "MAX_CAMIONS_FOYER": 4,
    "SEUIL_ALERTE": 0.25,      # risque pour les maisons à partir duquel les camions sont alertés
    "MAX_ALERTES": 3,          # nb de foyers menaçants alertés à la fois
}

CHEF = {
    "DELAI_COLLECTE_OFFRES": 2,
    "SCORE_MIN_ALERTE": {"FORET": 10, "MAISON": 100}, "SCORE_MIN_DEFAUT": 10,
    "PERIODE_RELANCE": 5, "DELAI_MAX_MISSION": 150,
    "MAX_ABANDONS_FOYER": 3, "DELAI_QUARANTAINE": 60, "DELAI_BLACKLIST": 60,
    "SLOTS_INITIAUX": 3,
    "PERIODE_PING": 10, "PERIODE_FOYER_MAJ": 3, "PERIODE_REEVAL": 10,
    "SEUIL_CRITIQUE": 100.0, "RATIO_REAFFECTATION": 0.5, "COOLDOWN_REAFF": 20,
    "TTL_CAMION": 40,
}

CAMION        = {"TAUX_RECHARGE_BASE": 4.0, "TAUX_RECHARGE_LAC": 8.0}
RAVITAILLEUR  = {"TAUX_REMPLISSAGE": 25.0, "DEBIT_TRANSFERT": 40.0}