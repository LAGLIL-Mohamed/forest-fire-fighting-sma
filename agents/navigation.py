"""Navigation locale partagée (Camion, Ravitailleur) : mémoire + A*."""
import heapq
import itertools

DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1),
              (1, 1), (1, -1), (-1, 1), (-1, -1)]


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


class MemoireLocale:
    DUREE_MEMOIRE_FEU = 4

    def __init__(self):
        self.terrain = {}
        self.feux = {}

    def maj(self, perception, tick):
        feux = perception["feux"]
        for c, t in perception["terrain"].items():
            self.terrain[c] = t
            if c in feux:
                self.feux[c] = tick
            else:
                self.feux.pop(c, None)

    def bloquees(self, tick, terrain_bloquant=(3,)):
        b = {c for c, t in self.terrain.items() if t in terrain_bloquant}
        b.update(c for c, t in self.feux.items()
                 if tick - t <= self.DUREE_MEMOIRE_FEU)
        return b

    def zone_securite(self, tick, rayon=2):
        """Cases proches d'un feu récent (R7) : évitées si possible."""
        z = set()
        for (x, y), t in self.feux.items():
            if tick - t <= self.DUREE_MEMOIRE_FEU:
                for dx in range(-rayon, rayon + 1):
                    for dy in range(-rayon, rayon + 1):
                        z.add((x + dx, y + dy))
        return z


def prochain_pas(depart, cible, taille, bloquees, portee=0, max_noeuds=3000,
                 penalisees=None, penalite=3):
    """A* 8 directions. `penalisees` : cases franchissables mais coûteuses
    (autres camions, zone de sécurité). None si arrivé ou bloqué."""
    if cheb(depart, cible) <= portee:
        return None
    penalisees = penalisees or ()

    def h(c):
        return max(0, cheb(c, cible) - portee)

    cpt = itertools.count()
    ouverts = [(h(depart), 0, next(cpt), depart)]
    g = {depart: 0}
    parent = {}
    ferme = set()
    meilleur, meilleur_cle = depart, (h(depart), 0)
    but, n = None, 0

    while ouverts and n < max_noeuds:
        _, gc, _, cur = heapq.heappop(ouverts)
        if cur in ferme:
            continue
        ferme.add(cur)
        n += 1
        if h(cur) == 0:
            but = cur
            break
        cle = (h(cur), gc)
        if cle < meilleur_cle:
            meilleur, meilleur_cle = cur, cle
        for dx, dy in DIRECTIONS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nxt[0] < taille and 0 <= nxt[1] < taille):
                continue
            if nxt in bloquees or nxt in ferme:
                continue
            ng = gc + 1 + (penalite if nxt in penalisees else 0)
            if ng < g.get(nxt, 10 ** 9):
                g[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(ouverts, (ng + h(nxt), ng, next(cpt), nxt))

    arrivee = but if but is not None else meilleur
    if arrivee == depart:
        return None
    cur = arrivee
    while parent[cur] != depart:
        cur = parent[cur]
    return cur