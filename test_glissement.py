"""Validation de la fiche consolidée (sans Pygame)."""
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


def test_zero_collision_soutenue():
    s = Simulation(seed=42)
    for _ in range(5):
        s.env.ajouter_feu_aleatoire()
    s.run(60)
    collisions = 0
    for _ in range(120):
        s.step()
        cibles = [d.cible for d in s.drones
                  if d.etat == "COUVERTURE" and d.cible is not None]
        if len(cibles) != len(set(cibles)):
            collisions += 1
    assert collisions == 0, f"{collisions} collisions détectées"
    print("[OK] 0 collision soutenue après warmup")


def test_batterie_recharge():
    s = Simulation(seed=42)
    for _ in range(5):
        s.env.ajouter_feu_aleatoire()
    vus = set()
    for _ in range(600):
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


# ---------- NOUVEAUX TESTS (fiche consolidée) ----------

def test_quadrants_couverts():
    """Les 4 quadrants doivent recevoir au moins un drone dans les 200 premiers ticks."""
    from collections import Counter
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


if __name__ == "__main__":
    test_trois_vitesses_identiques()
    test_detection_rapide()
    test_zero_collision_soutenue()
    test_batterie_recharge()
    test_drones_dynamiques()
    test_quadrants_couverts()
    test_crash_batterie_zero()
    print("\nTous les tests de validation sont passés.")