import pygame

import config as C
from simulation import Simulation
from vue_pygame import VuePygame
from logger import SimLogger


def executer(action, sim, etat):
    """Applique une action venue d'un bouton ou du clavier."""
    if not action:
        return
    nature, _, reste = action.partition(":")

    if nature == "equipe":
        type_, _, d = reste.partition(":")
        sim.modifier_equipe(type_, int(d))
    elif nature == "reglage":
        nom, _, d = reste.partition(":")
        if nom == "vitesse":
            etat["vitesse"] = max(0, min(len(C.DELAIS_MS) - 1, etat["vitesse"] + int(d)))
        else:
            sim.regler(nom, int(d))
    elif nature == "diff":
        sim.appliquer_difficulte(reste)
    elif nature == "pluie":
        sim.basculer_pluie()
    elif nature == "dir":
        sim.definir_vent(reste)
    elif nature == "scen":
        sim.reinitialiser(reste)
    elif nature == "reset":
        sim.reinitialiser()
    elif nature == "feu":
        sim.env.ajouter_feu_aleatoire()
    elif nature == "chef":
        sim.basculer_chef()
    elif nature == "pause":
        etat["pause"] = not etat["pause"]
    elif nature == "pas":
        sim.step()


def action_clavier(event):
    """Raccourcis clavier -> actions."""
    shift = bool(event.mod & pygame.KMOD_SHIFT)
    s = "-1" if shift else "+1"
    table = {
        pygame.K_p: "pause",
        pygame.K_SPACE: "pas",
        pygame.K_f: "feu",
        pygame.K_r: "pluie",
        pygame.K_n: "reset",
        pygame.K_d: f"equipe:drones:{s}",
        pygame.K_c: f"equipe:camions:{s}",
        pygame.K_v: f"equipe:ravitailleurs:{s}",
        pygame.K_h: f"reglage:hum:{s}",
        pygame.K_w: "reglage:vent:+1",
        pygame.K_s: "reglage:vent:-1",
        pygame.K_UP: "dir:N",
        pygame.K_DOWN: "dir:S",
        pygame.K_LEFT: "dir:O",
        pygame.K_RIGHT: "dir:E",
        pygame.K_1: "diff:Facile",
        pygame.K_2: "diff:Normal",
        pygame.K_3: "diff:Difficile",
        pygame.K_4: "diff:Extrême",
        pygame.K_x: "chef",        # coupe / rétablit le Chef (test du mode autonome)
    }
    return table.get(event.key)


def main():
    logger = SimLogger("simulation_log.txt", console=False)
    sim = Simulation(logger=logger)
    vue = VuePygame(C.TAILLE, C.TAILLE_CASE)

    etat = {"pause": False, "vitesse": C.VITESSE_INITIALE}
    temps = 0
    en_cours = True

    while en_cours:
        dt = vue.horloge.tick(60)
        if not etat["pause"]:
            temps += dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                en_cours = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    en_cours = False
                else:
                    executer(action_clavier(event), sim, etat)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                case = vue.case_sous_souris(event.pos)
                if case is not None:
                    sim.env.ajouter_feu(*case)          # clic sur la carte = allumer un feu
                else:
                    executer(vue.clic(event.pos), sim, etat)

        if not etat["pause"] and temps >= C.DELAIS_MS[etat["vitesse"]]:
            sim.step()
            temps = 0

        vue.dessiner(sim, etat["pause"], C.LABELS_VITESSE[etat["vitesse"]])
        vue.rafraichir()

    logger.fermer()
    vue.fermer()


if __name__ == "__main__":
    main()