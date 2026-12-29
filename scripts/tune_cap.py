# SPDX-License-Identifier: BSD-3-Clause
"""The ceiling on the dead zones of the proposed law: a zone of 1 refuses every demand, and the far zones reach 1 inside the longest approaches.

    ./intouch.sh scripts/tune_cap.py runs/tune_cap 8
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
NOM = {"propellant": [10000.0, 60000.0]}
GRID = [(3.0, 0.5), (4.0, 0.5), (6.0, 0.3), (6.0, 0.5), (8.0, 0.3), (8.0, 0.5), (12.0, 0.3), (12.0, 0.5)]
NEAR = 2.0
SCALES = (0.0, 1.0, 3.0)
PRESETS = ("corridor", "approach")


def scaled(k: float) -> dict:
    return {"p_floor": 0.02 * k, "p_slope": 0.002 * k, "v_floor": 0.001 * k, "v_slope": 0.00002 * k, "att_deg": 0.02 * k, "rate_deg": 0.002 * k}


def fly(job) -> dict:
    (far, cap), k, preset = job
    f = OUT / f"{preset}__nav{k}__d{far}_c{cap}.json"
    if not f.exists() or not f.stat().st_size:
        cfg = {"pilot": {"k_lat": 0.09, "deadband": far, "deadband_near": NEAR, "deadband_cap": cap, "bearing": 2.0},
               "guidance": {"a_brake": 0.002, "v_far": 0.25, "gate": 14.0}, "start": NOM, "nav": scaled(k)}
        subprocess.run(["./intouch.sh", "eval", "--preset", preset, "--baseline", "--episodes", "96", "--seeds", "11", "12",
                        "--config", json.dumps(cfg), "--out", str(f)], check=True, stdout=subprocess.DEVNULL)
    r = json.loads(f.read_text())
    return {"far": far, "cap": cap, "nav": k, "preset": preset, "success": r["success"], "fuel": r.get("fuel_kg_mean", 0.0), "time": r.get("time_s_mean", 0.0)}


OUT.mkdir(parents=True, exist_ok=True)
jobs = list(itertools.product(GRID, SCALES, PRESETS))
with ThreadPoolExecutor(PAR) as ex:
    rows = list(ex.map(fly, jobs))
(OUT / "summary.json").write_text(json.dumps(rows, indent=1))
for far, cap in GRID:
    for preset in PRESETS:
        line = [f"x{r['nav']} {r['success']:.3f} {r['fuel']:4.0f} {r['time']:5.0f}" for r in rows if (r["far"], r["cap"], r["preset"]) == (far, cap, preset)]
        print(f"d {far} c {cap} {preset[:4]}", " | ".join(line))
