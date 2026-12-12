import pygame

from simulation import Simulation
from vue_pygame import VuePygame
from logger import SimLogger


def main():
    TAILLE = 30
    logger = SimLogger("simulation_log.txt", console=True)
    sim = Simulation(taille=TAILLE, nb_drones=4, seed=42, logger=logger)
    vue = VuePygame(taille_grille=TAILLE, taille_case=20)

    vitesses = {1: ("Très lente", 5), 2: ("Normale", 15), 3: ("Rapide", 40)}
    cle, acc = 2, 0.0
    en_cours, en_pause = True, False

    while en_cours:
        dt = vue.horloge.tick(60)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                en_cours = False
            elif event.type == pygame.KEYDOWN:
                k = event.key
                if   k == pygame.K_p:     en_pause = not en_pause
                elif k == pygame.K_l:     logger.console = not logger.console
                elif k == pygame.K_UP:    sim.env.vent_dir = (0, -1)
                elif k == pygame.K_DOWN:  sim.env.vent_dir = (0, 1)
                elif k == pygame.K_LEFT:  sim.env.vent_dir = (-1, 0)
                elif k == pygame.K_RIGHT: sim.env.vent_dir = (1, 0)
                elif k == pygame.K_w:     sim.env.vent_force = min(1.0, sim.env.vent_force + 0.1)
                elif k == pygame.K_s:     sim.env.vent_force = max(0.0, sim.env.vent_force - 0.1)
                elif k == pygame.K_h:
                    if   sim.env.niveau_humidite < 0.2: sim.env.niveau_humidite = 0.4
                    elif sim.env.niveau_humidite < 0.4: sim.env.niveau_humidite = 0.1
                    else:                                sim.env.niveau_humidite = 0.2
                    sim.env.initialiser_humidite()
                elif k == pygame.K_f:     sim.env.ajouter_feu_aleatoire()
                elif k in (pygame.K_PLUS, pygame.K_KP_PLUS):   sim.ajouter_drone()
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS): sim.supprimer_drone()
                elif k == pygame.K_1: cle = 1
                elif k == pygame.K_2: cle = 2
                elif k == pygame.K_3: cle = 3

        nom_vitesse = vitesses[cle][0] + (" [PAUSE]" if en_pause else "")
        if not en_pause:
            intervalle = 1000.0 / vitesses[cle][1]
            acc += dt
            while acc >= intervalle:
                sim.step()
                acc -= intervalle

        vue.dessiner_env(sim.env, en_pause, nom_vitesse, sim.stats())
        vue.dessiner_drones(sim.drones)
        vue.rafraichir()

    logger.fermer()
    vue.fermer()


if __name__ == "__main__":
    main()