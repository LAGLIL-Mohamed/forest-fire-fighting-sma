"""Diagnostic des parties catastrophiques : python diag_pire_cas.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulation import Simulation
from rl import episode

PIRES = [1000029, 1000040, 1000064, 1000070, 1000088, 1000057]   # catastrophes
BONNES = [1000003, 1000011, 1000009, 1000004]                    # coût faible

_etat = {}
_step = Simulation.step


def _step_trace(self, *a, **k):
    r = _step(self, *a, **k)
    j = _etat.setdefault("j", {"sim": self, "detect": None, "envoi": None, "snap": {}})
    j["sim"] = self
    t = self.tick
    if j["detect"] is None and any((d.carte.feu_connu > 0).any() for d in self.drones):
        j["detect"] = t
    if j["envoi"] is None and any(c.etat != "DISPONIBLE" for c in self.camions):
        j["envoi"] = t
    if t in (20, 40, 80, 120, 160, 200):
        j["snap"][t] = (int((self.env.feu_intensite > 0).sum()),
                        sum(c.etat != "DISPONIBLE" for c in self.camions),
                        len(self.evaluateur.foyers))
    return r


Simulation.step = _step_trace


def une_partie(seed):
    _etat.clear()
    res = episode.jouer(None, seed)
    j = _etat.get("j")
    if j is None:
        return None
    s = j["sim"]
    return {"seed": seed, "cout": res["cout"], "maisons": res["maisons_perdues"],
            "detect": j["detect"], "envoi": j["envoi"], "snap": j["snap"],
            "vent": f"{getattr(s.env, 'vent_dir', '?')} x{getattr(s.env, 'vent_force', 0):.1f}",
            "camions": len(s.camions), "drones": len(s.drones)}


def ligne(r):
    sn = " | ".join(f"t{t}: {v[0]}f/{v[1]}c/{v[2]}fy" for t, v in sorted(r["snap"].items()))
    return (f"{r['seed']} coût {r['cout']:6.0f} maisons {r['maisons']:4.0f} "
            f"détection t={r['detect']} 1er camion t={r['envoi']} vent {r['vent']} "
            f"({r['drones']}d/{r['camions']}c)\n      {sn}")


if __name__ == "__main__":
    for titre, seeds in (("CATASTROPHES", PIRES), ("PARTIES RÉUSSIES", BONNES)):
        print(f"\n== {titre} ==   (f=cases en feu, c=camions engagés, fy=foyers)")
        for sd in seeds:
            r = une_partie(sd)
            print(ligne(r) if r else f"{sd} : aucune trace (episode n'appelle pas Simulation.step)")