import pygame


class VuePygame:
    COULEURS_ETAT = {
        "EXPLORATION": (0, 191, 255),   # cyan
        "COUVERTURE":  (255, 140, 0),   # orange
        "RECHARGE":    (220, 40, 40),   # rouge
        "IMMOBILE":    (60, 200, 80),   # vert
    }

    def __init__(self, taille_grille, taille_case=20):
        self.taille_grille = taille_grille
        self.taille_case   = taille_case
        self.largeur = taille_grille * taille_case
        self.hauteur = taille_grille * taille_case + 100
        pygame.init()
        self.ecran = pygame.display.set_mode((self.largeur, self.hauteur))
        pygame.display.set_caption("SMA Essaim Autonome — Batterie + CLAIM")
        self.horloge = pygame.time.Clock()
        self.police  = pygame.font.SysFont("Consolas", 13)

    def dessiner_env(self, env, en_pause, vitesse_txt, stats=None):
        self.ecran.fill((20, 20, 20))
        for y in range(self.taille_grille):
            for x in range(self.taille_grille):
                rect = pygame.Rect(x * self.taille_case,
                                   y * self.taille_case + 100,
                                   self.taille_case, self.taille_case)
                t = env.type_terrain[y, x]
                couleur = {0: (30, 30, 30), 1: (34, 139, 34),
                           2: (139, 69, 19), 3: (0, 105, 148),
                           4: (255, 215, 0)}[t]
                pygame.draw.rect(self.ecran, couleur, rect)
                if env.feu_intensite[y, x] > 0:
                    i = env.feu_intensite[y, x]
                    cf = (255, 255, 0) if i > 80 else (255, 140, 0) if i > 40 else (178, 34, 34)
                    pygame.draw.rect(self.ecran, cf, rect)
                pygame.draw.rect(self.ecran, (0, 0, 0), rect, 1)

        dirs = {(1, 0): "E➡", (-1, 0): "O⬅", (0, 1): "S⬇", (0, -1): "N⬆"}
        l1 = (f"VENT: {dirs.get(env.vent_dir,'?')} ({env.vent_force:.1f}) | "
              f"HUMIDITE: {env.niveau_humidite:.1f} | VITESSE: {vitesse_txt}")
        l2 = ("[Flèches]=Vent [W/S]=Force [H]=Humidité [F]=Feu "
              "[+/-]=Drones [1/2/3]=Vitesse [P]=Pause")
        l3 = "ETAT: PAUSE" if en_pause else "ETAT: EN COURS"
        if stats:
            def _fmt(v): return "-" if v is None else f"{v:.1f}"
            l3 += (f" | tick={stats['tick']} | drones={stats['nb_drones']} | "
                   f"feu={stats['feu_cases']} | front={_fmt(stats['age_moyen_front'])} | "
                   f"batt_basse={stats['nb_batterie_basse']}")
        self.ecran.blit(self.police.render(l1, True, (255, 255, 255)), (10, 10))
        self.ecran.blit(self.police.render(l2, True, (200, 200, 200)), (10, 35))
        self.ecran.blit(self.police.render(l3, True,
                        (255, 100, 100) if en_pause else (100, 255, 100)), (10, 60))

    def dessiner_drones(self, drones):
        tc = self.taille_case
        for d in drones:
            cx = d.x * tc + tc // 2
            cy = d.y * tc + tc // 2 + 100

            # Ligne vers la cible
            if d.cible is not None and (d.x, d.y) != d.cible:
                tx = d.cible[0] * tc + tc // 2
                ty = d.cible[1] * tc + tc // 2 + 100
                pygame.draw.line(self.ecran, (100, 100, 255), (cx, cy), (tx, ty), 1)
                pygame.draw.circle(self.ecran, (100, 100, 255), (tx, ty), 4, 1)

            couleur = self.COULEURS_ETAT.get(d.etat, (0, 191, 255))
            pygame.draw.circle(self.ecran, couleur, (cx, cy), tc // 2)
            pygame.draw.circle(self.ecran, couleur, (cx, cy), tc * 2, 1)

            # Jauge batterie (petit rectangle à droite)
            w = max(2, int(10 * d.batterie / 100))
            rx, ry = cx + tc // 2 + 2, cy - 3
            pygame.draw.rect(self.ecran, (60, 60, 60), (rx, ry, 10, 6))
            pygame.draw.rect(self.ecran, (0, 255, 0) if d.batterie > 40
                             else (255, 200, 0) if d.batterie > 20
                             else (255, 60, 60),
                             (rx, ry, w, 6))

    def rafraichir(self):
        pygame.display.flip()

    def fermer(self):
        pygame.quit()