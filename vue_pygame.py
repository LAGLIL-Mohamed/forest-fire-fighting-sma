import pygame


FOND         = (20, 20, 20)
BLANC        = (245, 245, 245)
NOIR         = (0, 0, 0)
ROUGE_CAMION = (200, 30, 30)
BLEU_EAU     = (40, 140, 255)

BANDEAU_H = 70
PANEL_W   = 330

NOMS_VENT = {(0, -1): "Nord", (0, 1): "Sud", (-1, 0): "Ouest", (1, 0): "Est"}


# ================================================================
#  Icônes
# ================================================================
def icone_feu(surf, cx, cy, s, intensite):
    if intensite > 80:
        ext, mil, cur = (255, 120, 0), (255, 200, 0), (255, 255, 160)
    elif intensite > 40:
        ext, mil, cur = (230, 60, 0), (255, 140, 0), (255, 220, 60)
    else:
        ext, mil, cur = (170, 30, 20), (220, 80, 0), (255, 160, 0)

    k = 0.75 + 0.25 * min(intensite, 100) / 100.0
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
    x0, y0 = cx - s // 2, cy - s // 2
    caisse = pygame.Rect(x0, y0 + int(s * 0.25), int(s * 0.65), int(s * 0.45))
    pygame.draw.rect(surf, BLANC, caisse)
    pygame.draw.rect(surf, ROUGE_CAMION,
                     (caisse.x, caisse.y + int(caisse.h * 0.4), caisse.w, max(2, int(caisse.h * 0.25))))
    cabine = pygame.Rect(caisse.right, y0 + int(s * 0.38), int(s * 0.3), int(s * 0.32))
    pygame.draw.rect(surf, ROUGE_CAMION, cabine)
    pygame.draw.rect(surf, (170, 220, 255),
                     (cabine.x + 2, cabine.y + 2, max(2, cabine.w - 4), max(2, int(cabine.h * 0.4))))
    pygame.draw.circle(surf, (255, 255, 0) if actif else (150, 150, 0),
                       (caisse.x + caisse.w // 2, caisse.y - 1), max(2, s // 9))
    r = max(2, s // 8)
    yr = caisse.bottom + 1
    pygame.draw.circle(surf, NOIR, (caisse.x + int(caisse.w * 0.22), yr), r)
    pygame.draw.circle(surf, NOIR, (cabine.x + cabine.w // 2, yr), r)
    pygame.draw.rect(surf, NOIR, caisse, 1)
    pygame.draw.rect(surf, NOIR, cabine, 1)
    if eau_ratio is not None:
        bw = int(s * 0.9)
        bx, by = cx - bw // 2, y0 - 2
        pygame.draw.rect(surf, (60, 60, 60), (bx, by, bw, 3))
        pygame.draw.rect(surf, BLEU_EAU, (bx, by, int(bw * max(0.0, min(1.0, eau_ratio))), 3))


def icone_drone(surf, cx, cy, s, couleur=(0, 191, 255), batterie_ratio=None):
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
    x0, y0 = cx - s // 2, cy - s // 2
    citerne = pygame.Rect(x0, y0 + int(s * 0.2), int(s * 0.9), int(s * 0.5))
    pygame.draw.ellipse(surf, (30, 90, 200), citerne)
    pygame.draw.ellipse(surf, NOIR, citerne, 1)
    g = [(cx, cy - int(s * 0.18)), (cx + int(s * 0.12), cy + int(s * 0.05)),
         (cx, cy + int(s * 0.14)), (cx - int(s * 0.12), cy + int(s * 0.05))]
    pygame.draw.polygon(surf, BLANC, g)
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
        self.grille_px = taille_grille * taille_case
        self.largeur = self.grille_px + PANEL_W
        self.hauteur = max(self.grille_px + BANDEAU_H, 740)

        pygame.init()
        self.ecran = pygame.display.set_mode((self.largeur, self.hauteur))
        pygame.display.set_caption("Simulation SMA - Incendie")
        self.horloge = pygame.time.Clock()
        self.police = pygame.font.SysFont("Consolas", 14)
        self.police_petite = pygame.font.SysFont("Consolas", 12)

        self.boutons = []          # [(rect, action)] reconstruits à chaque image
        self.px = self.grille_px + 10
        self.pw = PANEL_W - 20
        self._y = 0

    # ------------------------------------------------------------
    #  Interaction
    # ------------------------------------------------------------
    def case_sous_souris(self, pos):
        x, y = pos
        gy = y - BANDEAU_H
        if 0 <= x < self.grille_px and 0 <= gy < self.grille_px:
            return (x // self.taille_case, gy // self.taille_case)
        return None

    def clic(self, pos):
        for rect, action in self.boutons:
            if rect.collidepoint(pos):
                return action
        return None

    # ------------------------------------------------------------
    #  Dessin principal
    # ------------------------------------------------------------
    def dessiner(self, sim, en_pause, vitesse_txt):
        self.boutons = []
        self.ecran.fill(FOND)
        self._dessiner_env(sim.env)
        self._dessiner_agents(sim)
        self._dessiner_bandeau(sim, en_pause, vitesse_txt)
        self._dessiner_panneau(sim, en_pause, vitesse_txt)

    def _dessiner_env(self, env):
        c = self.taille_case
        for y in range(self.taille_grille):
            for x in range(self.taille_grille):
                rect = pygame.Rect(x * c, y * c + BANDEAU_H, c, c)
                t = env.type_terrain[y, x]
                if t == 0:   pygame.draw.rect(self.ecran, (30, 30, 30), rect)
                elif t == 1: pygame.draw.rect(self.ecran, (34, 139, 34), rect)
                elif t == 2: pygame.draw.rect(self.ecran, (139, 69, 19), rect)
                elif t == 3: pygame.draw.rect(self.ecran, (0, 105, 148), rect)
                elif t == 4: pygame.draw.rect(self.ecran, (150, 150, 150), rect)

                if env.feu_intensite[y, x] > 0:
                    pygame.draw.rect(self.ecran, (60, 15, 10), rect)
                    icone_feu(self.ecran, rect.centerx, rect.centery, c,
                              float(env.feu_intensite[y, x]))
                pygame.draw.rect(self.ecran, NOIR, rect, 1)

    def _dessiner_agents(self, sim):
        c = self.taille_case

        for camion in sim.camions:
            cx = int(camion.x * c + c / 2)
            cy = int(camion.y * c + c / 2 + BANDEAU_H)
            cible = camion.cible
            if camion.etat == "INTERVENTION" and cible is not None:
                tx = int(cible[0] * c + c / 2)
                ty = int(cible[1] * c + c / 2 + BANDEAU_H)
                pygame.draw.line(self.ecran, BLEU_EAU, (cx, cy), (tx, ty), 3)
                pygame.draw.circle(self.ecran, (180, 220, 255), (tx, ty), max(2, c // 5))
            icone_camion(self.ecran, cx, cy, c, camion.eau / (camion.capacite_max or 100.0),
                         actif=camion.etat in ("EN_ROUTE", "INTERVENTION"))

        for rav in sim.ravitailleurs:
            cx = int(rav.x * c + c / 2)
            cy = int(rav.y * c + c / 2 + BANDEAU_H)
            icone_ravitailleur(self.ecran, cx, cy, c, rav.reservoir_eau / rav.capacite_max)

        for drone in sim.drones:
            cx = int(drone.x * c + c / 2)
            cy = int(drone.y * c + c / 2 + BANDEAU_H)
            couleur = (255, 165, 0) if drone.etat in ("RECHARGE", "IMMOBILE") else (0, 191, 255)
            icone_drone(self.ecran, cx, cy, c, couleur, drone.batterie / 100.0)

    def _dessiner_bandeau(self, sim, en_pause, vitesse_txt):
        env = sim.env
        vent = NOMS_VENT.get(tuple(env.vent_dir), str(env.vent_dir))
        l1 = (f"VENT: {vent} ({env.vent_force:.1f}) | HUMIDITE: {env.niveau_humidite:.2f} | "
              f"PROPAGATION: x{env.propagation:.1f} | PLUIE: {'OUI' if env.pluie else 'non'}")
        l2 = (f"DIFFICULTE: {sim.difficulte_nom} | SCENARIO: {sim.scenario_nom} | "
              f"VITESSE: {vitesse_txt} | {'PAUSE' if en_pause else 'EN COURS'}")
        self.ecran.blit(self.police_petite.render(l1, True, (255, 255, 255)), (8, 6))
        self.ecran.blit(self.police_petite.render(l2, True,
                        (255, 120, 120) if en_pause else (120, 255, 120)), (8, 24))
        self._dessiner_legende(48)

    def _dessiner_legende(self, y):
        x, s = 14, 18
        elements = [
            ("Feu",    lambda cx, cy: icone_feu(self.ecran, cx, cy, s, 60)),
            ("Camion", lambda cx, cy: icone_camion(self.ecran, cx, cy, s)),
            ("Drone",  lambda cx, cy: icone_drone(self.ecran, cx, cy, s)),
            ("Ravit.", lambda cx, cy: icone_ravitailleur(self.ecran, cx, cy, s)),
        ]
        for nom, dessiner in elements:
            dessiner(x + s // 2, y + 8)
            txt = self.police_petite.render(nom, True, (220, 220, 220))
            self.ecran.blit(txt, (x + s + 6, y + 2))
            x += s + 12 + txt.get_width() + 14
        hint = self.police_petite.render("Clic sur la carte = feu", True, (170, 170, 170))
        self.ecran.blit(hint, (self.grille_px - hint.get_width() - 8, y + 2))

    # ------------------------------------------------------------
    #  Panneau de contrôle
    # ------------------------------------------------------------
    def _bouton(self, rect, label, action, actif=False):
        survol = rect.collidepoint(pygame.mouse.get_pos())
        couleur = (70, 130, 70) if actif else ((95, 95, 120) if survol else (55, 55, 70))
        pygame.draw.rect(self.ecran, couleur, rect, border_radius=4)
        pygame.draw.rect(self.ecran, (120, 120, 140), rect, 1, border_radius=4)
        txt = self.police_petite.render(label, True, BLANC)
        self.ecran.blit(txt, txt.get_rect(center=rect.center))
        self.boutons.append((rect, action))

    def _section(self, titre):
        self._y += 4
        self.ecran.blit(self.police.render(titre, True, (255, 200, 90)), (self.px, self._y))
        pygame.draw.line(self.ecran, (90, 90, 90),
                         (self.px, self._y + 17), (self.px + self.pw, self._y + 17))
        self._y += 22

    def _reglage(self, label, valeur, act_moins, act_plus):
        y = self._y
        self.ecran.blit(self.police_petite.render(label, True, (220, 220, 220)),
                        (self.px, y + 5))
        self.ecran.blit(self.police_petite.render(str(valeur), True, BLANC),
                        (self.px + 150, y + 5))
        self._bouton(pygame.Rect(self.px + self.pw - 58, y, 26, 22), "-", act_moins)
        self._bouton(pygame.Rect(self.px + self.pw - 28, y, 26, 22), "+", act_plus)
        self._y += 26

    def _rangee(self, items, hauteur=24):
        """items : [(label, action, actif)] répartis sur la largeur du panneau."""
        n = len(items)
        gap = 6
        w = (self.pw - gap * (n - 1)) // n
        for i, (label, action, actif) in enumerate(items):
            self._bouton(pygame.Rect(self.px + i * (w + gap), self._y, w, hauteur),
                         label, action, actif)
        self._y += hauteur + 5

    def _texte(self, ligne, couleur=(210, 210, 210)):
        self.ecran.blit(self.police_petite.render(ligne, True, couleur), (self.px, self._y))
        self._y += 15

    def _dessiner_panneau(self, sim, en_pause, vitesse_txt):
        pygame.draw.rect(self.ecran, (28, 28, 36),
                         (self.grille_px, 0, PANEL_W, self.hauteur))
        pygame.draw.line(self.ecran, (90, 90, 90), (self.grille_px, 0),
                         (self.grille_px, self.hauteur))
        self._y = 6
        env = sim.env
        eq = sim.equipe()

        self._section("EQUIPE")
        self._reglage("Drones",        eq["drones"],        "equipe:drones:-1",        "equipe:drones:+1")
        self._reglage("Camions",       eq["camions"],       "equipe:camions:-1",       "equipe:camions:+1")
        self._reglage("Ravitailleurs", eq["ravitailleurs"], "equipe:ravitailleurs:-1", "equipe:ravitailleurs:+1")

        self._section("DIFFICULTE")
        self._rangee([(nom, f"diff:{nom}", sim.difficulte_nom == nom)
                      for nom in ("Facile", "Normal", "Difficile", "Extrême")])
        auto = f"1/{sim.feux_auto_periode}t" if sim.feux_auto_periode else "OFF"
        self._reglage("Force du vent", f"{env.vent_force:.1f}", "reglage:vent:-1", "reglage:vent:+1")
        self._reglage("Humidité sol",  f"{env.niveau_humidite:.2f}", "reglage:hum:-1", "reglage:hum:+1")
        self._reglage("Propagation",   f"x{env.propagation:.1f}", "reglage:prop:-1", "reglage:prop:+1")
        self._reglage("Feux auto",     auto, "reglage:auto:-1", "reglage:auto:+1")
        self._rangee([("Pluie " + ("ON" if env.pluie else "OFF"), "pluie", env.pluie)])
        self._rangee([("Vent N", "dir:N", tuple(env.vent_dir) == (0, -1)),
                      ("S", "dir:S", tuple(env.vent_dir) == (0, 1)),
                      ("O", "dir:O", tuple(env.vent_dir) == (-1, 0)),
                      ("E", "dir:E", tuple(env.vent_dir) == (1, 0))])

        self._section("SCENARIO")
        noms = sim.scenarios
        for i in range(0, len(noms), 2):
            self._rangee([(n, f"scen:{n}", sim.scenario_nom == n) for n in noms[i:i + 2]])
        self._rangee([("Relancer (garde l'équipe)", "reset", False)])

        self._section("ACTIONS")
        self._rangee([("Feu aléatoire", "feu", False),
                      ("Reprendre" if en_pause else "Pause", "pause", en_pause),
                      ("Pas", "pas", False)])
        self._reglage("Vitesse", vitesse_txt, "reglage:vitesse:-1", "reglage:vitesse:+1")

        s = sim.stats()
        self._section("METRIQUES")
        det = f"{s['delai_detection']}t" if s["delai_detection"] is not None else "-"
        reac = f"{s['delai_reaction']}t" if s["delai_reaction"] is not None else "-"
        self._texte(f"Tick {s['tick']}  |  cases en feu: {s['feu_cases']}")
        self._texte(f"Brûlé: {s['cases_brulees']} cases | maisons: "
                    f"{s['maisons_restantes']}/{s['maisons_initiales']}")
        self._texte(f"Détection: {det}  Réaction: {reac}")
        self._texte(f"Eau utilisée: {s['eau_consommee']:.0f}  livrée: {s['eau_livree']:.0f}")
        self._texte(f"Occupation camions: {s['occupation_camions']:.0f}%")
        self._texte(f"Messages: {s['messages']} ({s['messages_par_tick']:.1f}/tick)")
        self._texte(f"Drones crashés: {s['drones_crashes']}  batt moy: {s['batterie_moyenne']:.0f}%")

    # ------------------------------------------------------------
    def rafraichir(self):
        pygame.display.flip()

    def fermer(self):
        pygame.quit()