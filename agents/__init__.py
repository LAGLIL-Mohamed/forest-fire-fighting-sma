def __init__(self, drone_id, x_grille, y_grille, taille_case, zone_x):
        # ... (autres variables)
        
        # --- BATTERIE QUASI INFINIE POUR TEST ---
        self.batterie = 999999.0   # Énorme réserve
        self.conso_mouvement = 0.0 # Aucune consommation en bougeant
        self.conso_tick = 0.0      # Aucune consommation au fil du temps
        self.seuil_retour = 0.0    # Ne déclenchera jamais le retour à la base    
        