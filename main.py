import os
import sys

import pygame

import config as C
from simulation import Simulation
from vue_pygame import VuePygame
from logger import SimLogger

# Modèles utilisés par --tout (tous les agents appris). Ceux qui manquent sont ignorés.
MODELES_TOUT = {
    "drone": "rl/modeles/drone_im.pt",
    "camion": "rl/modeles/camion_dag.pt",
    "ravitailleur": "rl/modeles/rav_ppo.pt",
    "evaluateur": "rl/modeles/evaluateur_foyers.pt",
    "predicteur": "rl/modeles/evaluateur_cnn.pt",
    "chef": "rl/modeles/chef_cfp_im.pt",
}


def _arg(nom, defaut=None):
    if nom in sys.argv:
        i = sys.argv.index(nom)
        if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--"):
            return sys.argv[i + 1]
    return defaut


def _existe(chemin, role):
    if chemin and os.path.exists(chemin):
        return True
    if chemin:
        print(f"[IA] {role} : fichier introuvable ({chemin}) -> règles d'origine")
    return False


def charger_politique():
    """python main.py --politique rl/modeles/drone_im.pt   (ou un .npz de l'ancienne version)"""
    chemin = _arg("--politique", MODELES_TOUT["drone"] if "--tout" in sys.argv else None)
    if not _existe(chemin, "drones"):
        return None
    if chemin.endswith(".pt"):
        from rl.agent_drone import PolitiqueDroneRL
        return PolitiqueDroneRL.charger(chemin)
    from rl.politiques import PolitiqueDrone
    return PolitiqueDrone.charger(chemin)


def charger_politique_camion():
    """python main.py --camion rl/modeles/camion_dag.pt"""
    chemin = _arg("--camion", MODELES_TOUT["camion"] if "--tout" in sys.argv else None)
    if not _existe(chemin, "camions"):
        return None
    from rl.agent_camion import PolitiqueCamionRL
    return PolitiqueCamionRL.charger(chemin)


def charger_cerveau_evaluateur():
    """python main.py --evaluateur rl/modeles/evaluateur_foyers.pt [--predicteur rl/modeles/evaluateur_cnn.pt]"""
    tout = "--tout" in sys.argv
    chemin = _arg("--evaluateur", MODELES_TOUT["evaluateur"] if tout else None)
    pred = _arg("--predicteur", MODELES_TOUT["predicteur"])
    if not (_existe(chemin, "Évaluateur") and _existe(pred, "prédicteur de feu")):
        return None
    from rl.agent_evaluateur import PolitiqueEvaluateur
    return PolitiqueEvaluateur.charger(chemin, pred)


def charger_politique_chef():
    """python main.py --chef rl/modeles/chef_cfp_im.pt"""
    chemin = _arg("--chef", MODELES_TOUT["chef"] if "--tout" in sys.argv else None)
    if not _existe(chemin, "Chef"):
        return None
    from rl.agent_chef import PolitiqueChef
    return PolitiqueChef.charger(chemin)


def charger_politique_ravitailleur():
    """python main.py --rav rl/modeles/rav_ppo.pt"""
    chemin = _arg("--rav", MODELES_TOUT["ravitailleur"] if "--tout" in sys.argv else None)
    if not _existe(chemin, "ravitailleurs"):
        return None
    from rl.agent_rav import PolitiqueRavRL
    return PolitiqueRavRL.charger(chemin)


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
    elif nature == "politique":
        if etat.get("pol_apprise") is None:
            print("Aucune politique de drones chargée (lancer avec --politique fichier.pt ou --tout)")
        else:
            utilise = sim.politique_drone is not None
            sim.definir_politique(None if utilise else etat["pol_apprise"])
            print("Drones :", "règles d'origine" if utilise else "politique apprise")
    elif nature == "ravitailleur":
        if etat.get("pol_rav") is None:
            print("Aucune politique de ravitailleurs chargée (lancer avec --rav fichier.pt ou --tout)")
        else:
            utilise = sim.politique_ravitailleur is not None
            sim.definir_politique_ravitailleur(None if utilise else etat["pol_rav"])
            print("Ravitailleurs :", "règles d'origine" if utilise else "politique apprise")
    elif nature == "cerveaux":
        if etat.get("cerveau_eval") is None and etat.get("pol_chef") is None:
            print("Aucun Évaluateur/Chef appris chargé (lancer avec --evaluateur, --chef ou --tout)")
        else:
            utilise = sim.cerveau_eval is not None or sim.politique_chef is not None
            if utilise:
                sim.definir_cerveaux(None, None)
            else:
                sim.definir_cerveaux(etat["cerveau_eval"], etat["pol_chef"])
            print("Évaluateur et Chef :", "règles d'origine" if utilise else "modèles appris")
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
        pygame.K_x: "chef",          # coupe / rétablit le Chef (test du mode autonome)
        pygame.K_k: "politique",     # bascule règles / politique apprise des drones
        pygame.K_j: "cerveaux",      # bascule règles / modèles appris de l'Évaluateur et du Chef
        pygame.K_l: "ravitailleur",  # bascule règles / politique apprise des ravitailleurs
    }
    return table.get(event.key)


def main():
    logger = SimLogger("simulation_log.txt", console=False)
    pol = charger_politique()
    cerveau_eval = charger_cerveau_evaluateur()
    pol_chef = charger_politique_chef()
    pol_rav = charger_politique_ravitailleur()
    sim = Simulation(logger=logger, politique_drone=pol,
                     politique_camion=charger_politique_camion(),
                     politique_ravitailleur=pol_rav,
                     cerveau_eval=cerveau_eval, politique_chef=pol_chef)
    print("Agents appris :",
          ", ".join(n for n, v in (("drones", sim.politique_drone), ("camions", sim.politique_camion),
                                   ("ravitailleurs", sim.politique_ravitailleur),
                                   ("Évaluateur", sim.cerveau_eval), ("Chef", sim.politique_chef))
                    if v is not None) or "aucun (règles d'origine)")
    vue = VuePygame(C.TAILLE, C.TAILLE_CASE)

    etat = {"pause": False, "vitesse": C.VITESSE_INITIALE, "pol_apprise": pol,
            "pol_rav": pol_rav,
            "cerveau_eval": cerveau_eval, "pol_chef": pol_chef}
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
    if "--equipe" in sys.argv:
        from rl.equipe import ParamsEquipe
        ParamsEquipe.charger(sys.argv[sys.argv.index("--equipe") + 1]).appliquer()
    main()