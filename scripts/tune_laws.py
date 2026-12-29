# SPDX-License-Identifier: BSD-3-Clause
"""Validation selection of the comparison laws (the validation rule in docs/test_families.md), the test seeds untouched.

    ./intouch.sh scripts/tune_laws.py runs/tune 8

Every setting flies seeds 11 and 12 (96 flights each) from the three start sets at navigation scales 0 and 1, on the
closing profile of DCG, with the dead zones of the default law, the tuned fixed-gain law or DCG. A setting is feasible with at most two failures in each of the six cells.
The chosen one has the least mean nitrogen from 150 to 260 m over the two scales.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

OUT = pathlib.Path(sys.argv[1])
PAR = int(sys.argv[2])
BASE = {"start": {"propellant": [10000.0, 60000.0]}, "guidance": {"a_brake": 0.002, "v_far": 0.25, "gate": 14.0}}
# Dead zones as the selection gave them to the two laws of the paper: the default (factor 1, ceiling 1), the tuned
# fixed-gain law (3 far, 2 near) and DCG (6 far, 2 near), the last two with a ceiling of 0.5.
ZONES = {1.0: {"deadband": 1.0, "deadband_near": 0.0, "deadband_cap": 1.0}, 3.0: {"deadband": 3.0, "deadband_near": 2.0, "deadband_cap": 0.5},
         6.0: {"deadband": 6.0, "deadband_near": 2.0, "deadband_cap": 0.5}}
SETTINGS = [("two_level", {"k_far": kf, "k_near": 0.09, "g_switch": gs}, z) for kf in (0.005, 0.01, 0.02) for gs in (15.0, 30.0, 60.0) for z in (3.0, 6.0)]
SETTINGS += [("mpc", {"t_replan": tr}, z) for tr in (10.0, 30.0) for z in (1.0, 3.0, 6.0)]
SETTINGS += [("zem", {}, z) for z in (1.0, 3.0, 6.0)]
CELLS = [(p, k) for p in ("final", "corridor", "approach") for k in (0.0, 1.0)]


def scaled(k: float) -> dict:
    return {"p_floor": 0.02 * k, "p_slope": 0.002 * k, "v_floor": 0.001 * k, "v_slope": 0.00002 * k, "att_deg": 0.02 * k, "rate_deg": 0.002 * k}


def tag(law, prm, z):
    return law + "".join(f"_{k}{v}" for k, v in sorted(prm.items())) + f"_z{z}"


def fly(job) -> dict:
    (law, prm, z), (preset, k) = job
    f = OUT / f"{preset}__nav{k}__{tag(law, prm, z)}.json"
    if not f.exists() or not f.stat().st_size:
        cfg = {**BASE, "nav": scaled(k), "pilot": {"k_lat": 0.09, **ZONES[z], "law": law, "law_params": prm}}
        subprocess.run(["nice", "-n", "5", "./intouch.sh", "eval", "--preset", preset, "--baseline", "--episodes", "96", "--seeds", "11", "12",
                        "--config", json.dumps(cfg), "--out", str(f)], check=True, stdout=subprocess.DEVNULL)
    r = json.loads(f.read_text())
    return {"law": law, "params": prm, "zones": z, "preset": preset, "nav": k, "episodes": r["episodes"],
            "failures": r["episodes"] - round(r["success"] * r["episodes"]), "fuel": r.get("fuel_kg_mean", 0.0), "time": r.get("time_s_mean", 0.0)}


OUT.mkdir(parents=True, exist_ok=True)
jobs = [(s, c) for s in SETTINGS for c in CELLS]
# The long approaches first, so the pool ends on short jobs.
jobs.sort(key=lambda j: {"approach": 0, "corridor": 1, "final": 2}[j[1][0]])
with ThreadPoolExecutor(PAR) as ex:
    rows = list(ex.map(fly, jobs))
summary = {}
for law in dict.fromkeys(s[0] for s in SETTINGS):
    cands = []
    for s in (s for s in SETTINGS if s[0] == law):
        rs = [r for r in rows if r["law"] == law and r["params"] == s[1] and r["zones"] == s[2]]
        corr = [r["fuel"] for r in rs if r["preset"] == "corridor"]
        cands.append({"params": s[1], "zones": s[2], "feasible": all(r["failures"] <= 2 for r in rs), "failures": sum(r["failures"] for r in rs),
                      "corridor_fuel": sum(corr) / len(corr), "cells": rs})
    ok = [c for c in cands if c["feasible"]]
    best = min(ok, key=lambda c: c["corridor_fuel"]) if ok else min(cands, key=lambda c: (c["failures"], c["corridor_fuel"]))
    summary[law] = {"chosen": best["params"], "chosen_zones": best["zones"], "chosen_feasible": best["feasible"], "candidates": cands}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
for law, s in summary.items():
    print(law, "chosen", s["chosen"], "zones", s["chosen_zones"], "feasible" if s["chosen_feasible"] else "NOT feasible")
    for c in s["candidates"]:
        print("  ", c["params"], c["zones"], "ok" if c["feasible"] else "--", c["failures"], round(c["corridor_fuel"]))
