# SPDX-License-Identifier: BSD-3-Clause
"""The dead zones of the converging-line law, far from the port and near it, from perfect navigation up to three times the errors.

    ./intouch.sh scripts/tune_dead_zones.py runs/tune_dead 6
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
GRID = [(3.0, 0.0)] + list(itertools.product((3.0, 4.0, 6.0), (1.0, 1.5, 2.0))) + list(itertools.product((8.0, 12.0), (2.0, 2.5))) + [(6.0, 2.5)]
FAR_OUT = [(3.0, 0.0), (6.0, 2.0), (8.0, 2.0), (12.0, 2.0), (6.0, 2.5)]
SCALES = (0.0, 0.5, 1.0, 2.0, 3.0)
PRESETS = ("final", "corridor")


def scaled(k: float) -> dict:
    return {"p_floor": 0.02 * k, "p_slope": 0.002 * k, "v_floor": 0.001 * k, "v_slope": 0.00002 * k, "att_deg": 0.02 * k, "rate_deg": 0.002 * k}


def fly(job) -> dict:
    (far, near), k, preset = job
    f = OUT / f"{preset}__nav{k}__d{far}_n{near}.json"
    if not f.exists() or not f.stat().st_size:
        cfg = {"pilot": {"k_lat": 0.09, "deadband": far, "deadband_near": near, "bearing": 2.0},
               "guidance": {"a_brake": 0.002, "v_far": 0.25, "gate": 14.0}, "start": NOM, "nav": scaled(k)}
        subprocess.run(["./intouch.sh", "eval", "--preset", preset, "--baseline", "--episodes", "96", "--seeds", "11", "12",
                        "--config", json.dumps(cfg), "--out", str(f)], check=True, stdout=subprocess.DEVNULL)
    r = json.loads(f.read_text())
    return {"far": far, "near": near, "nav": k, "preset": preset, "success": r["success"], "fuel": r.get("fuel_kg_mean", 0.0), "time": r.get("time_s_mean", 0.0)}


OUT.mkdir(parents=True, exist_ok=True)
jobs = list(itertools.product(GRID, SCALES, PRESETS)) + list(itertools.product(FAR_OUT, (0.0, 1.0, 2.0, 3.0), ("approach",)))
with ThreadPoolExecutor(PAR) as ex:
    rows = list(ex.map(fly, jobs))
(OUT / "summary.json").write_text(json.dumps(rows, indent=1))
for far, near in GRID:
    for preset in PRESETS + ("approach",):
        line = [f"x{r['nav']} {r['success']:.3f} {r['fuel']:4.0f}" for r in rows if r["far"] == far and r["near"] == near and r["preset"] == preset]
        if line:
            print(f"d {far} n {near} {preset[:4]}", " | ".join(line))
