class SimLogger:
    """Logger fichier + console pour débugger la simulation."""

    def __init__(self, nom_fichier="simulation_log.txt", console=True):
        self.nom_fichier = nom_fichier
        self.console = console
        with open(self.nom_fichier, "w", encoding="utf-8") as f:
            f.write("=== DEMARRAGE DE LA SIMULATION ===\n")

    def log_tick(self, tick, info_feu, info_drones, nb_drones=None):
        with open(self.nom_fichier, "a", encoding="utf-8") as f:
            f.write(f"\n--- TICK {tick} ---\n")
            f.write(f"[FEU] {info_feu}\n")
            for ligne in info_drones:
                f.write(f"{ligne}\n")
        if self.console:
            n = nb_drones if nb_drones is not None else len(info_drones)
            print(f"[TICK {tick}] {info_feu} | Drones actifs: {n}")

    def fermer(self):
        with open(self.nom_fichier, "a", encoding="utf-8") as f:
            f.write("\n=== FIN DE LA SIMULATION ===\n")