import pygame


# ---------- Couleurs ----------
FOND         = (20, 20, 20)
BLANC        = (245, 245, 245)
NOIR         = (0, 0, 0)
ROUGE_CAMION = (200, 30, 30)
BLEU_EAU     = (40, 140, 255)


# ================================================================
#  Icônes (dessinées autour du centre (cx, cy), taille s en pixels)
# ================================================================
def icone_feu(surf, cx, cy, s, intensite):
    """Flamme : plus l'intensité est forte, plus elle est claire et grande."""
    if intensite > 80:
        ext, mil, cur = (255, 120, 0), (255, 200, 0), (255, 255, 160)
    elif intensite > 40:
        ext, mil, cur = (230, 60, 0), (255, 140, 0), (255, 220, 60)
    else:
        ext, mil, cur = (170, 30, 20), (220, 80, 0), (255, 160, 0)

    k = 0.75 + 0.25 * min(intensite, 100) / 100.0   # taille selon l'intensité
    w = s * k

    def pts(liste):
        return [(cx + (px - 0.5) * w, cy + (py - 0.5) * w) for px, py in liste]

    flamme = [(0.50, 0.02), (0.62, 0.28), (0.78, 0.38), (0.88, 0.65),
              (0.72, 0.92), (0.50, 0.98), (0.28, 0.92), (0.12, 0.65),
              (0.26, 0.40), (0.38, 0.30)]
    milieu = [(0.50, 0.30), (0.66, 0.55), (0.70, 0.78),
              (0.50, 0.92), (0.30, 0.78), (0.34, 0.55)]
    coeur  = [(0.50, 0.56), (0.60, 0.76), (0.50, 0.90), (0.40, 0.76)]

    pygame.draw.polygon(surf, ext, pts(flamme))
    pygame.draw.polygon(surf, mil, pts(milieu))
    pygame.draw.polygon(surf, cur, pts(coeur))


def icone_camion(surf, cx, cy, s, eau_ratio=None, actif=False):
    """Camion de pompiers vu de côté : caisse blanche à bande rouge, cabine,
    roues noires, gyrophare. Barre d'eau bleue au-dessus."""
    x0, y0 = cx - s // 2, cy - s // 2
    # caisse
    caisse = pygame.Rect(x0, y0 + int(s * 0.25), int(s * 0.65), int(s * 0.45))
    pygame.draw.rect(surf, BLANC, caisse)
    pygame.draw.rect(surf, ROUGE_CAMION,
                     (caisse.x, caisse.y + int(caisse.h * 0.4), caisse.w, max(2, int(caisse.h * 0.25))))
    # cabine
    cabine = pygame.Rect(caisse.right, y0 + int(s * 0.38), int(s * 0.3), int(s * 0.32))
    pygame.draw.rect(surf, ROUGE_CAMION, cabine)
    pygame.draw.rect(surf, (170, 220, 255),
                     (cabine.x + 2, cabine.y + 2, max(2, cabine.w - 4), max(2, int(cabine.h * 0.4))))
    # gyrophare
    pygame.draw.circle(surf, (255, 255, 0) if actif else (150, 150, 0),
                       (caisse.x + caisse.w // 2, caisse.y - 1), max(2, s // 9))
    # roues
    r = max(2, s // 8)
    yr = caisse.bottom + 1
    pygame.draw.circle(surf, NOIR, (caisse.x + int(caisse.w * 0.22), yr), r)
    pygame.draw.circle(surf, NOIR, (cabine.x + cabine.w // 2, yr), r)
    # contour
    pygame.draw.rect(surf, NOIR, caisse, 1)
    pygame.draw.rect(surf, NOIR, cabine, 1)
    # niveau d'eau
    if eau_ratio is not None:
        bw = int(s * 0.9)
        bx, by = cx - bw // 2, y0 - 2
        pygame.draw.rect(surf, (60, 60, 60), (bx, by, bw, 3))
        pygame.draw.rect(surf, BLEU_EAU, (bx, by, int(bw * max(0.0, min(1.0, eau_ratio))), 3))


def icone_drone(surf, cx, cy, s, couleur=(0, 191, 255), batterie_ratio=None):
    """Quadricoptère vu de dessus : 4 rotors reliés à un corps central."""
    d = int(s * 0.38)
    r = max(3, int(s * 0.22))
    for dx, dy in ((-d, -d), (d, -d), (-d, d), (d, d)):
        pygame.draw.line(surf, (90, 90, 90), (cx, cy), (cx + dx, cy + dy), 2)
        pygame.draw.circle(surf, (210, 210, 210), (cx + dx, cy + dy), r)
        pygame.draw.circle(surf, NOIR, (cx + dx, cy + dy), r, 1)
    pygame.draw.circle(surf, couleur, (cx, cy), max(3, int(s * 0.2)))
    pygame.draw.circle(surf, NOIR, (cx, cy), max(3, int(s * 0.2)), 1)
    if batterie_ratio is not None:
        bw = int(s * 0.8)
        bx, by = cx - bw // 2, cy + int(s * 0.55)
        pygame.draw.rect(surf, (60, 60, 60), (bx, by, bw, 3))
        c = (60, 200, 60) if batterie_ratio > 0.3 else (230, 60, 60)
        pygame.draw.rect(surf, c, (bx, by, int(bw * max(0.0, min(1.0, batterie_ratio))), 3))


def icone_ravitailleur(surf, cx, cy, s, eau_ratio=None):
    """Citerne bleue (ellipse) sur châssis, avec goutte blanche."""
    x0, y0 = cx - s // 2, cy - s // 2
    citerne = pygame.Rect(x0, y0 + int(s * 0.2), int(s * 0.9), int(s * 0.5))
    pygame.draw.ellipse(surf, (30, 90, 200), citerne)
    pygame.draw.ellipse(surf, NOIR, citerne, 1)
    # goutte
    g = [(cx, cy - int(s * 0.18)), (cx + int(s * 0.12), cy + int(s * 0.05)),
         (cx, cy + int(s * 0.14)), (cx - int(s * 0.12), cy + int(s * 0.05))]
    pygame.draw.polygon(surf, BLANC, g)
    # roues
    r = max(2, s // 8)
    yr = citerne.bottom
    pygame.draw.circle(surf, NOIR, (citerne.x + int(citerne.w * 0.25), yr), r)
    pygame.draw.circle(surf, NOIR, (citerne.x + int(citerne.w * 0.75), yr), r)
    if eau_ratio is not None:
        bw = int(s * 0.9)
        bx, by = cx - bw // 2, y0 - 1
        pygame.draw.rect(surf, (60, 60, 60), (bx, by, bw, 3))
        pygame.draw.rect(surf, BLEU_EAU, (bx, by, int(bw * max(0.0, min(1.0, eau_ratio))), 3))


# ================================================================
class VuePygame:
    def __init__(self, taille_grille, taille_case=20):
        self.taille_grille = taille_grille
        self.taille_case = taille_case
        self.largeur = taille_grille * taille_case
        self.hauteur = taille_grille * taille_case + 100

        pygame.init()
        self.ecran = pygame.display.set_mode((self.largeur, self.hauteur))
        pygame.display.set_caption("Simulation SMA - Incendie")
        self.horloge = pygame.time.Clock()
        self.police = pygame.font.SysFont("Consolas", 14)
        self.police_petite = pygame.font.SysFont("Consolas", 12)

    # ------------------------------------------------------------
    def dessiner_env(self, env, en_pause, vitesse_txt):
        self.ecran.fill(FOND)
        c = self.taille_case

        for y in range(self.taille_grille):
            for x in range(self.taille_grille):
                rect = pygame.Rect(x * c, y * c + 100, c, c)
                t = env.type_terrain[y, x]

                if t == 0:   pygame.draw.rect(self.ecran, (30, 30, 30), rect)      # cendre
                elif t == 1: pygame.draw.rect(self.ecran, (34, 139, 34), rect)     # forêt
                elif t == 2: pygame.draw.rect(self.ecran, (139, 69, 19), rect)     # maison
                elif t == 3: pygame.draw.rect(self.ecran, (0, 105, 148), rect)     # eau
                elif t == 4: pygame.draw.rect(self.ecran, (150, 150, 150), rect)   # base

                # Feu : fond sombre + flamme (jamais un simple carré coloré)
                if env.feu_intensite[y, x] > 0:
                    pygame.draw.rect(self.ecran, (60, 15, 10), rect)
                    icone_feu(self.ecran, rect.centerx, rect.centery, c,
                              float(env.feu_intensite[y, x]))

                pygame.draw.rect(self.ecran, NOIR, rect, 1)

        # --- HUD ---
        l1 = (f"VENT: {env.vent_dir} (Force: {env.vent_force:.1f}) | "
              f"HUMIDITE: {env.niveau_humidite:.1f} | VITESSE: {vitesse_txt}")
        l2 = "COMMANDES: [Fleches]=Vent  [H]=Humidite  [F]=Feu  [P]=Pause"
        l3 = "ETAT: EN PAUSE" if en_pause else "ETAT: EN COURS"

        self.ecran.blit(self.police.render(l1, True, (255, 255, 255)), (10, 8))
        self.ecran.blit(self.police.render(l2, True, (200, 200, 200)), (10, 28))
        self.ecran.blit(self.police.render(l3, True, (255, 100, 100) if en_pause
                                           else (100, 255, 100)), (10, 48))
        self._dessiner_legende()

    def _dessiner_legende(self):
        """Légende avec les vraies icônes, en bas du bandeau."""
        y = 82
        x = 14
        s = 18
        elements = [
            ("Feu",     lambda cx, cy: icone_feu(self.ecran, cx, cy, s, 60)),
            ("Camion",  lambda cx, cy: icone_camion(self.ecran, cx, cy, s)),
            ("Drone",   lambda cx, cy: icone_drone(self.ecran, cx, cy, s)),
            ("Ravit.",  lambda cx, cy: icone_ravitailleur(self.ecran, cx, cy, s)),
        ]
        for nom, dessiner in elements:
            dessiner(x + s // 2, y)
            txt = self.police_petite.render(nom, True, (220, 220, 220))
            self.ecran.blit(txt, (x + s + 6, y - 6))
            x += s + 12 + txt.get_width() + 14

    # ------------------------------------------------------------
    def dessiner_agents(self, drones, camions, ravitailleurs):
        c = self.taille_case

        # 1. Camions (+ jet d'eau vers la cible pendant l'arrosage)
        for camion in camions:
            cx = int(camion.x * c + c / 2)
            cy = int(camion.y * c + c / 2 + 100)
            cible = getattr(camion, "cible", None)
            if getattr(camion, "etat", "") == "INTERVENTION" and cible is not None:
                tx = int(cible[0] * c + c / 2)
                ty = int(cible[1] * c + c / 2 + 100)
                pygame.draw.line(self.ecran, BLEU_EAU, (cx, cy), (tx, ty), 3)
                pygame.draw.circle(self.ecran, (180, 220, 255), (tx, ty), max(2, c // 5))
            cap = getattr(camion, "capacite_max", 100.0) or 100.0
            icone_camion(self.ecran, cx, cy, c, camion.eau / cap,
                         actif=getattr(camion, "etat", "") in ("EN_ROUTE", "INTERVENTION"))

        # 2. Ravitailleurs
        for rav in ravitailleurs:
            cx = int(rav.x * c + c / 2)
            cy = int(rav.y * c + c / 2 + 100)
            icone_ravitailleur(self.ecran, cx, cy, c,
                               rav.reservoir_eau / rav.capacite_max)

        # 3. Drones (au-dessus : ils volent) - orange en recharge, rien si crashé
        for drone in drones:
            if getattr(drone, "etat", "") == "CRASH":
                continue
            cx = int(drone.x * c + c / 2)
            cy = int(drone.y * c + c / 2 + 100)
            couleur = (255, 165, 0) if drone.etat in ("RECHARGE", "IMMOBILE") \
                else (0, 191, 255)
            icone_drone(self.ecran, cx, cy, c, couleur, drone.batterie / 100.0)

    def rafraichir(self):
        pygame.display.flip()

    def fermer(self):
        pygame.quit()