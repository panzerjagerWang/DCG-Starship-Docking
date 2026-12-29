# SPDX-License-Identifier: BSD-3-Clause
"""Tune the classical guidance for nitrogen on the validation seeds, the test seeds untouched.

    ./intouch.sh scripts/tune_guidance.py runs/tune 3

First a grid on the corridor, then the six cheapest that keep 99 % success on the short and
the long range too. The winner has the least nitrogen relative to the default gains, averaged
over the three ranges, among those with at least 99 % on all of them.
"""
from __future__ import annotations

import itertools
import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

OUT = pathlib.Path(sys.argv[1])
PAR = int(sys.argv[2])
NOM = {"start": {"propellant": [10000.0, 60000.0]}}
DEFAULT = (0.06, 0.003, 0.5, 1.0, 0.0)
GRID = list(itertools.product((0.04, 0.06, 0.09), (0.002, 0.003, 0.0045), (0.35, 0.5, 0.7), (1.0, 1.5), (0.0,)))
# The cheapest of those sit on the grid's edge in every gain: go on past it.
GRID += [c for c in itertools.product((0.02, 0.03, 0.04), (0.002,), (0.25, 0.35), (1.5, 2.0, 3.0), (0.0,)) if c not in GRID]
# The converging line: the lateral gain follows the closing rate.
GRID += list(itertools.product((0.03, 0.06), (0.002,), (0.25, 0.35), (1.5, 2.0, 3.0), (1.5, 2.0, 3.0)))
GRID += list(itertools.product((0.06, 0.09), (0.002,), (0.2, 0.25), (3.0, 4.0, 5.0), (2.0,)))


def fly(preset: str, cand: tuple) -> dict:
    k, a, v, d, c = cand
    f = OUT / (f"{preset}__k{k}_a{a}_v{v}_d{d}" + (f"_c{c}" if c else "") + ".json")
    if not f.exists() or not f.stat().st_size:
        cfg = {**NOM, "pilot": {"k_lat": k, "deadband": d, "bearing": c}, "guidance": {"a_brake": a, "v_far": v, "gate": 14.0}}
        subprocess.run(["./intouch.sh", "eval", "--preset", preset, "--baseline", "--episodes", "96", "--seeds", "11", "12",
                        "--config", json.dumps(cfg), "--out", str(f)], check=True, stdout=subprocess.DEVNULL)
    r = json.loads(f.read_text())
    return {"success": r["success"], "fuel": r.get("fuel_kg_mean", 1e9), "time": r.get("time_s_mean", 0.0)}


OUT.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(PAR) as ex:
    corridor = dict(zip(GRID, ex.map(lambda c: fly("corridor", c), GRID)))
    cheap = sorted((c for c in GRID if corridor[c]["success"] >= 0.99), key=lambda c: corridor[c]["fuel"])[:6]
    cands = list(dict.fromkeys(cheap + [DEFAULT]))
    others = {p: dict(zip(cands, ex.map(lambda c: fly(p, c), cands))) for p in ("final", "approach")}
table = {c: {"corridor": corridor[c], "final": others["final"][c], "approach": others["approach"][c]} for c in cands}
rel = {c: sum(table[c][p]["fuel"] / table[DEFAULT][p]["fuel"] for p in table[c]) / 3.0 for c in cands}
ok = [c for c in cands if all(table[c][p]["success"] >= 0.99 for p in table[c])]
best = min(ok, key=lambda c: rel[c]) if ok else DEFAULT
summary = {"grid_size": len(GRID), "default": DEFAULT, "best": best, "best_rel_fuel": rel[best],
           "candidates": [{"k_lat": c[0], "a_brake": c[1], "v_far": c[2], "deadband": c[3], "bearing": c[4], "rel_fuel": rel[c], **table[c]} for c in cands],
           "corridor": [{"k_lat": c[0], "a_brake": c[1], "v_far": c[2], "deadband": c[3], "bearing": c[4], **corridor[c]} for c in GRID]}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: summary[k] for k in ("default", "best", "best_rel_fuel")}))
