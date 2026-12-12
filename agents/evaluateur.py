"""Évaluateur : fusionne les témoignages des drones et publie au Chef la liste
COMPLÈTE et SCORÉE des zones en feu. Il n'accède plus à l'environnement : le
type de terrain vient des drones (repli sur env seulement si absent)."""

SCORE_MAISON       = 100.0
SCORE_FORET        = 10.0
POIDS_INTENSITE    = 0.2
BONUS_FRONT_MAX    = 4.0      # case de bordure (peu de voisins en feu) = atteignable
BONUS_PROX_MAISON  = 15.0     # forêt à <= RAYON_PROX_MAISON d'une maison en feu
RAYON_PROX_MAISON  = 3

TTL_ZONE           = 30       # zone non rafraîchie depuis N ticks : oubliée
DELAI_IGNORE_ETEINT = 8       # on ignore les témoignages périmés juste après extinction
PERIODE_ENVOI      = 3
MAX_ZONES_ENVOYEES = 80


class Evaluateur:
    def __init__(self, agent_id="Evaluateur_1", bus=None, chef_id="Chef_1"):
        self.id = agent_id
        self.bus = bus
        self.chef_id = chef_id
        if self.bus is not None:
            self.bus.enregistrer_agent(self.id)

        # {(x, y): {"type", "intensite", "vu", "score"}}
        self.zones_prioritaires = {}
        self._eteintes = {}                 # cell -> tick jusqu'où on l'ignore
        self._a_envoye_non_vide = False
        self.tick = 0

    # ------------------------------------------------------------
    def _type_zone(self, cell, terrain, env):
        t = terrain.get(cell)
        if t is None and env is not None:            # repli (anciens messages)
            t = int(env.type_terrain[cell[1], cell[0]])
        return {2: "MAISON", 1: "FORET"}.get(t)

    def etape(self, env, messages_recus):
        self.tick += 1
        changement = False

        for msg in messages_recus:
            if msg.get("performative") != "INFORM":
                continue
            content = msg.get("content", {}) or {}
            t = content.get("type")

            if t in ("nouvelles_cases", "front"):
                cases = content.get("cases" if t == "nouvelles_cases" else "front", {})
                terrain = content.get("terrain", {}) or {}
                for cell, intensite in cases.items():
                    cell = tuple(cell)
                    if intensite <= 0 or self._eteintes.get(cell, -1) > self.tick:
                        continue
                    typ = self._type_zone(cell, terrain, env)
                    if typ is None:
                        continue
                    z = self.zones_prioritaires.get(cell)
                    if z is None:
                        changement = True
                        self.zones_prioritaires[cell] = {
                            "type": typ, "intensite": float(intensite),
                            "vu": self.tick, "score": 0.0}
                    else:
                        z.update(type=typ, intensite=float(intensite), vu=self.tick)

            elif t == "feux_disparus":
                for cell in content.get("cases", ()):
                    if self.zones_prioritaires.pop(tuple(cell), None) is not None:
                        changement = True

            elif t == "feu_eteint":
                cell = tuple(content.get("cell", ()))
                self._eteintes[cell] = self.tick + DELAI_IGNORE_ETEINT
                if self.zones_prioritaires.pop(cell, None) is not None:
                    changement = True

        # Péremption : une zone que plus personne ne confirme est oubliée
        for cell in [c for c, z in self.zones_prioritaires.items()
                     if self.tick - z["vu"] > TTL_ZONE]:
            del self.zones_prioritaires[cell]
            changement = True
        for cell in [c for c, e in self._eteintes.items() if e <= self.tick]:
            del self._eteintes[cell]

        if (changement or self.tick % PERIODE_ENVOI == 0) and \
                (self.zones_prioritaires or self._a_envoye_non_vide):
            self._envoyer_priorites()

    # ------------------------------------------------------------
    def _scorer(self):
        zones = self.zones_prioritaires
        maisons = [c for c, z in zones.items() if z["type"] == "MAISON"]
        for (x, y), z in zones.items():
            if z["type"] == "MAISON":
                s = SCORE_MAISON + POIDS_INTENSITE * z["intensite"]
            else:
                voisins = sum(1 for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                              if (dx or dy) and (x + dx, y + dy) in zones)
                s = SCORE_FORET + POIDS_INTENSITE * z["intensite"]
                s += BONUS_FRONT_MAX * (8 - voisins) / 8.0
                if any(max(abs(mx - x), abs(my - y)) <= RAYON_PROX_MAISON
                       for mx, my in maisons):
                    s += BONUS_PROX_MAISON
            z["score"] = s

    def _envoyer_priorites(self):
        if not self.bus:
            return
        self._scorer()
        top = sorted(
            [{"cell": k, "score": v["score"], "type": v["type"],
              "intensite": v["intensite"]}
             for k, v in self.zones_prioritaires.items()],
            key=lambda z: (-z["score"], z["cell"])
        )[:MAX_ZONES_ENVOYEES]
        self._a_envoye_non_vide = bool(top)
        # La liste est COMPLÈTE (vide incluse) : le Chef retire ce qui manque.
        self.bus.envoyer({
            "performative": "INFORM",
            "sender": self.id,
            "receiver": self.chef_id,
            "content": {"type": "priorites", "zones": top},
            "timestamp": self.tick,
        })