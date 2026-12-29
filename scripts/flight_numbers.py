# SPDX-License-Identifier: BSD-3-Clause
"""The flight numbers of the paper, from the per-flight records in results/flights.

    python3 scripts/flight_numbers.py results/flights results/flight_numbers.json

Success is pooled over the training seeds of an arm with a Wilson interval, and listed per
training seed. Nitrogen and time are over successful flights. A paired saving compares two
arms flight by flight, on the flights that both completed.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import sys

PRESETS = ("final", "corridor", "approach")
CONDITIONS = ("nominal", "heavy", "thruster_out", "nav_x0", "nav_x05", "nav_x2", "nav_x3", "full_physics")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mean(x: list[float]) -> float:
    return sum(x) / len(x) if x else float("nan")


def load(root: pathlib.Path) -> dict:
    """{(preset, cond): {arm: {member: result}}}, where an arm's members are its training seeds."""
    table: dict = {}
    for f in sorted(root.glob("*__*__*.json")):
        preset, cond, name = f.stem.split("__")
        m = re.fullmatch(r"(.+)_s(\d+)", name)
        arm, member = (m.group(1), int(m.group(2))) if m else (name, 0)
        table.setdefault((preset, cond), {}).setdefault(arm, {})[member] = json.loads(f.read_text())
    return table


def summarize(members: dict) -> dict:
    flights = [fl for r in members.values() for fl in r["flights"]]
    ok = [fl for fl in flights if fl["outcome"] == "success"]
    k, n = len(ok), len(flights)
    lo, hi = wilson(k, n)
    # A flight that emptied the tank; rcs_end is the nitrogen left at its end.
    dry = sum(fl["rcs_end"] < 1.0 for fl in flights)
    per = {str(s): {"success": mean([fl["outcome"] == "success" for fl in r["flights"]]),
                    "fuel": mean([fl["fuel"] for fl in r["flights"] if fl["outcome"] == "success"]),
                    "time": mean([fl["time"] for fl in r["flights"] if fl["outcome"] == "success"])}
           for s, r in members.items()}
    fuels = [p["fuel"] for p in per.values() if p["fuel"] == p["fuel"]]
    out = {"n": n, "success": k / n if n else 0.0, "wilson": [lo, hi], "fuel": mean([fl["fuel"] for fl in ok]),
           "time": mean([fl["time"] for fl in ok]), "n2_dry": dry, "per_seed": per, "fuel_min": min(fuels, default=float("nan")),
           "fuel_max": max(fuels, default=float("nan")), "outcomes": {}}
    for r in members.values():
        for o, v in r["outcomes"].items():
            out["outcomes"][o] = out["outcomes"].get(o, 0) + v
    caught = [r["captured_of_good"] for r in members.values() if "captured_of_good" in r]
    out["captured_of_good"] = mean(caught)
    for key in ("peak_tension", "peak_compression", "peak_shear", "peak_bending"):
        vals = [r[key] for r in members.values() if key in r]
        out[key] = max(vals, default=float("nan"))
    p95 = [r["contact_p95"] for r in members.values() if "contact_p95" in r]
    out["contact_p95"] = {k: max(x[k] for x in p95) for k in p95[0]} if p95 else {}
    return out


def paired(a: dict, b: dict) -> dict | None:
    """Saving of arm a against arm b: every member of a against the single or matching member of b.
    Two runs share their starts only when they flew the same number of flights per seed."""
    rows = {}
    for s, ra in a.items():
        rb = b.get(s) or next(iter(b.values()))
        if len(ra["flights"]) != len(rb["flights"]):
            return None
        sav, base = [], []
        for fa, fb in zip(ra["flights"], rb["flights"]):
            assert (fa["seed"], fa["env"]) == (fb["seed"], fb["env"])
            if fa["outcome"] == "success" and fb["outcome"] == "success":
                sav.append(fb["fuel"] - fa["fuel"])
                base.append(fb["fuel"])
        rows[str(s)] = {"pairs": len(sav), "saving_kg": mean(sav), "saving_pct": 100.0 * mean(sav) / mean(base) if base else float("nan")}
    pct = [r["saving_pct"] for r in rows.values()]
    return {"per_seed": rows, "pct_mean": mean(pct), "pct_min": min(pct), "pct_max": max(pct)}


def main():
    root, dest = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    table = load(root)
    out: dict = {"arms": {}, "paired": {}}
    for (preset, cond), arms in table.items():
        key = f"{preset}__{cond}"
        out["arms"][key] = {arm: summarize(m) for arm, m in arms.items()}
        for base in ("default", "fixed", "dcg", "dcg64"):
            if base in arms:
                for arm, m in arms.items():
                    pair = paired(m, arms[base]) if arm != base else None
                    if pair:
                        out["paired"].setdefault(key, {}).setdefault(arm, {})[base] = pair
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    for preset in PRESETS:
        for cond in CONDITIONS:
            arms = out["arms"].get(f"{preset}__{cond}")
            if not arms:
                continue
            print(f"\n{preset} {cond}")
            for arm, s in sorted(arms.items()):
                pair = out["paired"].get(f"{preset}__{cond}", {}).get(arm, {})
                ps = "".join(f" {b} {p['pct_mean']:+.1f}%[{p['pct_min']:+.1f},{p['pct_max']:+.1f}]" for b, p in pair.items())
                print(f"  {arm:14s} {100 * s['success']:6.2f}% n={s['n']:4d} [{100 * s['wilson'][0]:.1f},{100 * s['wilson'][1]:.1f}]"
                      f" fuel {s['fuel']:7.1f} [{s['fuel_min']:.0f},{s['fuel_max']:.0f}] time {s['time']:7.1f} dry {s['n2_dry']}{ps}")


if __name__ == "__main__":
    main()
