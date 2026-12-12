import pygame
from environnement import EnvironnementIntelligent
from vue_pygame import VuePygame
from message_bus import MessageBus

from agents.drone import Drone
from agents.evaluateur import Evaluateur
from agents.chef_unite import ChefUnite
from agents.camion import Camion
from agents.ravitailleur import Ravitailleur

def main():
    TAILLE = 30
    TAILLE_CASE = 20
    env = EnvironnementIntelligent(TAILLE)
    vue = VuePygame(TAILLE, TAILLE_CASE)
    bus = MessageBus()
    
    BASE_POS = (15, 15)   # La base est au centre
    LAC_POS = (7, 22)     # Le lac est en bas à gauche
    
    # 1. Les Drones
    drones = [
        Drone("Drone_1", 7, 7, TAILLE, (7, 7), BASE_POS, bus),
        Drone("Drone_2", 22, 7, TAILLE, (22, 7), BASE_POS, bus),
        Drone("Drone_3", 7, 22, TAILLE, (7, 22), BASE_POS, bus),
        Drone("Drone_4", 22, 22, TAILLE, (22, 22), BASE_POS, bus)
    ]
    
    # 2. L'Évaluateur et le Chef
    evaluateur = Evaluateur("Evaluateur_1", bus=bus, chef_id="Chef_1")
    chef = ChefUnite("Chef_1", bus=bus, evaluateur_id="Evaluateur_1")
    
    # 3. Les Camions (au centre, sur la base)
    camions = [
        Camion("Camion_1", 14, 14, TAILLE, BASE_POS, bus),
        Camion("Camion_2", 16, 14, TAILLE, BASE_POS, bus),
        Camion("Camion_3", 15, 16, TAILLE, BASE_POS, bus)
    ]
    
    # 4. Le Ravitailleur
    ravitailleurs = [
        Ravitailleur("Rav_1", 15, 15, TAILLE, LAC_POS, bus)
    ]
    
    temps_ecoule = 0
    delai_maj = 300
    vitesse_txt = "Normale"
    en_cours = True
    en_pause = False
    
    while en_cours:
        dt = vue.horloge.tick(60) 
        if not en_pause:
            temps_ecoule += dt
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                en_cours = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_p: en_pause = not en_pause
                elif event.key == pygame.K_f: env.ajouter_feu_aleatoire()
                elif event.key == pygame.K_h:
                    if env.niveau_humidite < 0.2: env.niveau_humidite = 0.4
                    elif env.niveau_humidite < 0.4: env.niveau_humidite = 0.1
                    else: env.niveau_humidite = 0.2
                    env.initialiser_humidite()
                elif event.key == pygame.K_UP: env.vent_dir = (0, -1)
                elif event.key == pygame.K_DOWN: env.vent_dir = (0, 1)
                elif event.key == pygame.K_LEFT: env.vent_dir = (-1, 0)
                elif event.key == pygame.K_RIGHT: env.vent_dir = (1, 0)
                
        if not en_pause and temps_ecoule > delai_maj:
            env.mettre_a_jour()
            
            # 1. Drones
            for d in drones:
                msgs = d.etape(env)
                bus.distribuer_messages(msgs)
            
            # 2. Évaluateur
            msgs_eval = bus.recevoir(evaluateur.id)
            evaluateur.etape(env, msgs_eval)
            
            # 3. Chef d'unité
            msgs_chef = chef.etape()
            bus.distribuer_messages(msgs_chef)
            
            # 4. Camions
            for c in camions:
                msgs = c.etape(env)
                bus.distribuer_messages(msgs)
                
            # 5. Ravitailleurs
            for r in ravitailleurs:
                msgs = r.etape(env)
                bus.distribuer_messages(msgs)
                
            temps_ecoule = 0
            
        vue.dessiner_env(env, en_pause, vitesse_txt)
        vue.dessiner_agents(drones, camions, ravitailleurs)
        vue.rafraichir()
        
    vue.fermer()

if __name__ == "__main__":
    main()