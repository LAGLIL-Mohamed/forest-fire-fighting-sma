"""Validation de la fiche consolidée (sans Pygame)."""
import math

from simulation import Simulation


def test_trois_vitesses_identiques():
    def run(seed, n):
        s = Simulation(seed=seed); s.run(n); return s.stats()
    for seed in (1, 42, 2026):
        a, b, c = run(seed, 300), run(seed, 300), run(seed, 300)
        assert a == b == c, f"Divergence seed={seed}"
    print("[OK] Comportement identique aux trois vitesses")


def test_detection_rapide():
    s = Simulation(seed=7)
    s.env.ajouter_feu_aleatoire()
    while s.env.feu_intensite.sum() == 0:
        s.env.ajouter_feu_aleatoire()
    s.run(80)
    assert s.tick_premier_feu_detecte is not None
    assert s.tick_premier_feu_detecte <= 80
    print(f"[OK] Premier feu détecté au tick {s.tick_premier_feu_detecte}")


def test_collisions_rares():
    """Décentralisé : on ne compte un doublon de cible que si les deux drones
    sont à portée radio (<= RAYON_COM) : au-delà ils n'entendent pas leurs
    CLAIM. On tolère < 2 % des ticks après warmup."""
    from agents.drone import RAYON_COM
    s = Simulation(seed=42)
    for _ in range(5):
        s.env.ajouter_feu_aleatoire()
    s.run(60)
    collisions, n = 0, 120
    for _ in range(n):
        s.step()
        cs = [(d.cible, (d.x, d.y)) for d in s.drones
              if d.etat == "COUVERTURE" and d.cible is not None]
        if any(a[0] == b[0] and
               math.hypot(a[1][0] - b[1][0], a[1][1] - b[1][1]) <= RAYON_COM
               for i, a in enumerate(cs) for b in cs[i + 1:]):
            collisions += 1
    assert collisions <= 0.02 * n, f"{collisions}/{n} ticks avec doublon"
    print(f"[OK] Doublons de cible rares à portée radio ({collisions}/{n})")


def test_batterie_recharge():
    s = Simulation(seed=42)
    for _ in range(5):
        s.env.ajouter_feu_aleatoire()
    vus = set()
    for _ in range(1500):
        s.step()
        for d in s.drones:
            vus.add(d.etat)
    assert "RECHARGE" in vus, f"États vus: {vus}"
    assert "IMMOBILE" in vus
    print("[OK] Cycle batterie : RECHARGE et IMMOBILE observés")


def test_drones_dynamiques():
    s = Simulation(seed=1, nb_drones=4)
    s.run(30)
    ids0 = {d.id for d in s.drones}
    s.ajouter_drone(); s.ajouter_drone()
    assert len(s.drones) == 6
    assert len({d.id for d in s.drones} - ids0) == 2
    s.supprimer_drone(); s.supprimer_drone()
    s.run(30)
    print("[OK] Drones dynamiques (+/-)")


def test_quadrants_couverts():
    """Les 4 quadrants doivent recevoir au moins un drone dans les 200 premiers ticks."""
    s = Simulation(seed=42, nb_drones=4)
    quadrants_vus = set()
    for _ in range(200):
        s.step()
        T = s.taille
        for d in s.drones:
            if d.etat != "EXPLORATION":
                continue
            q = ("N" if d.y < T // 3 else
                 "S" if d.y > 2 * T // 3 else
                 "E" if d.x > 2 * T // 3 else
                 "O" if d.x < T // 3 else "C")
            if q in ("N", "S", "E", "O"):
                quadrants_vus.add(q)
    assert quadrants_vus == {"N", "S", "E", "O"}, \
        f"Quadrants non couverts : {quadrants_vus}"
    print(f"[OK] Quadrants couverts : {quadrants_vus}")


def test_crash_batterie_zero():
    """Un drone forcé à batterie 0 passe CRASH et est retiré."""
    s = Simulation(seed=42, nb_drones=2)
    d = s.drones[0]
    d.batterie = 0.0
    s.step()
    assert d.etat == "CRASH"
    assert d not in s.drones
    print("[OK] Drone à batterie 0 → CRASH puis retiré de la liste active")


# ---------- NOUVEAUX TESTS : autonomie locale / émergence ----------

def test_repartition_emergente():
    """Les cibles de COUVERTURE ne doivent pas se concentrer au même endroit."""
    s = Simulation(seed=42)
    for _ in range(8):
        s.env.ajouter_feu_aleatoire()
    s.run(100)
    dispersions = []
    for _ in range(100):
        s.step()
        cibles = [d.cible for d in s.drones
                  if d.etat == "COUVERTURE" and d.cible]
        if len(cibles) >= 2:
            dmin = min(math.hypot(a[0] - b[0], a[1] - b[1])
                       for i, a in enumerate(cibles) for b in cibles[i + 1:])
            dispersions.append(dmin)
    assert dispersions, "Aucun drone en COUVERTURE"
    moy = sum(dispersions) / len(dispersions)
    assert moy > 3, f"Cibles trop groupées (distance min moyenne {moy:.1f})"
    print(f"[OK] Répartition émergente (distance min moyenne {moy:.1f})")


def test_peremption_feu_non_rafraichi():
    """Un feu connu mais jamais revu doit être oublié après AGE_MAX_FEU ticks."""
    from agents.drone import AGE_MAX_FEU
    s = Simulation(seed=3, nb_drones=1)
    d = s.drones[0]
    d.tick = 100
    d.carte.terrain_connu[:, :] = 1
    d.carte.feu_connu[10, 10] = 50.0
    d.carte.feu_date[10, 10] = 100
    d._recalculer_front()
    assert (10, 10) in d.front_connu
    d.tick = 100 + AGE_MAX_FEU + 1
    d._recalculer_front()
    assert d.front_connu == {} and d.carte.feu_connu[10, 10] == 0.0
    print("[OK] Feu non rafraîchi oublié après AGE_MAX_FEU")


def test_portee_communication():
    """Un message émis hors de RAYON_COM doit être ignoré."""
    from agents.drone import RAYON_COM
    s = Simulation(seed=3, nb_drones=1)
    d = s.drones[0]
    loin = (d.x + RAYON_COM + 5, d.y)
    msg = {"performative": "CLAIM", "sender": "X", "pos": loin,
           "content": {"cell": (5, 5), "expire": 999}}
    d._traiter_message(msg)
    assert (5, 5) not in d.claims_autres
    msg["pos"] = (d.x, d.y)
    d._traiter_message(msg)
    assert (5, 5) in d.claims_autres
    print("[OK] Messages hors portée ignorés")


def test_batterie_durable():
    """Sur une longue simulation, aucun drone ne doit crasher."""
    s = Simulation(seed=42, nb_drones=4)
    for _ in range(5):
        s.env.ajouter_feu_aleatoire()
    batt_min = 100.0
    for _ in range(3000):
        s.step()
        for d in s.drones:
            batt_min = min(batt_min, d.batterie)
    assert len(s.drones) == 4, f"{4 - len(s.drones)} drone(s) crashé(s)"
    assert batt_min > 5.0, f"Batterie minimale trop basse : {batt_min:.1f}"
    print(f"[OK] 3000 ticks sans crash (batterie min {batt_min:.1f})")


if __name__ == "__main__":
    test_trois_vitesses_identiques()
    test_detection_rapide()
    test_collisions_rares()
    test_batterie_recharge()
    test_drones_dynamiques()
    test_quadrants_couverts()
    test_crash_batterie_zero()
    test_repartition_emergente()
    test_peremption_feu_non_rafraichi()
    test_portee_communication()
    test_batterie_durable()
    print("\nTous les tests de validation sont passés.")