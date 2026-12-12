"""Navigation locale partagée (Camion, Ravitailleur).

- MemoireLocale : ce que l'agent a lui-même perçu (terrain, feux récents).
- prochain_pas  : A* 8 directions sur la carte CONNUE. Les cases jamais vues
                  sont considérées libres (optimisme) ; l'agent replanifie à
                  chaque tick dès qu'il découvre un obstacle.
"""
import heapq
import itertools

DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1),
              (1, 1), (1, -1), (-1, 1), (-1, -1)]


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


class MemoireLocale:
    DUREE_MEMOIRE_FEU = 4      # un feu vu il y a plus longtemps n'est plus un obstacle sûr

    def __init__(self):
        self.terrain = {}      # (x, y) -> type de terrain
        self.feux = {}         # (x, y) -> dernier tick où on y a vu du feu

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


def prochain_pas(depart, cible, taille, bloquees, portee=0, max_noeuds=3000):
    """Prochaine case sur le meilleur chemin vers 'cible' (on s'arrête dès
    qu'on est à distance de Chebyshev <= portee). Retourne None si on est déjà
    arrivé ou si on ne peut plus se rapprocher. Si le but est inaccessible,
    on va vers la case atteignable la plus proche."""
    if cheb(depart, cible) <= portee:
        return None

    def h(c):
        return max(0, cheb(c, cible) - portee)

    compteur = itertools.count()
    ouverts = [(h(depart), 0, next(compteur), depart)]
    g = {depart: 0}
    parent = {}
    ferme = set()
    meilleur, meilleur_cle = depart, (h(depart), 0)
    but = None
    n = 0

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
            ng = gc + 1
            if ng < g.get(nxt, 10 ** 9):
                g[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(ouverts, (ng + h(nxt), ng, next(compteur), nxt))

    arrivee = but if but is not None else meilleur
    if arrivee == depart:
        return None
    cur = arrivee
    while parent[cur] != depart:
        cur = parent[cur]
    return cur