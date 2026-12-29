# SPDX-License-Identifier: BSD-3-Clause
"""The best fixed lateral gain when it may also take the far and near dead zones: the matched comparator of the proposed law.

    ./intouch.sh scripts/tune_fixed.py runs/tune_fixed 6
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
GAINS = (0.02, 0.04, 0.09)
ZONES = ((1.5, 0.0), (3.0, 2.0), (6.0, 2.0))
SCALES = (0.0, 1.0)
PRESETS = ("final", "corridor")


def scaled(k: float) -> dict:
    return {"p_floor": 0.02 * k, "p_slope": 0.002 * k, "v_floor": 0.001 * k, "v_slope": 0.00002 * k, "att_deg": 0.02 * k, "rate_deg": 0.002 * k}


def fly(job) -> dict:
    gain, (far, near), k, preset = job
    f = OUT / f"{preset}__nav{k}__k{gain}_d{far}_n{near}.json"
    if not f.exists() or not f.stat().st_size:
        cfg = {"pilot": {"k_lat": gain, "deadband": far, "deadband_near": near, "bearing": 0.0},
               "guidance": {"a_brake": 0.002, "v_far": 0.25, "gate": 14.0}, "start": NOM, "nav": scaled(k)}
        subprocess.run(["./intouch.sh", "eval", "--preset", preset, "--baseline", "--episodes", "96", "--seeds", "11", "12",
                        "--config", json.dumps(cfg), "--out", str(f)], check=True, stdout=subprocess.DEVNULL)
    r = json.loads(f.read_text())
    return {"gain": gain, "far": far, "near": near, "nav": k, "preset": preset, "success": r["success"], "fuel": r.get("fuel_kg_mean", 0.0), "time": r.get("time_s_mean", 0.0)}


OUT.mkdir(parents=True, exist_ok=True)
jobs = list(itertools.product(GAINS, ZONES, SCALES, PRESETS))
with ThreadPoolExecutor(PAR) as ex:
    rows = list(ex.map(fly, jobs))
(OUT / "summary.json").write_text(json.dumps(rows, indent=1))
for gain, (far, near) in itertools.product(GAINS, ZONES):
    for preset in PRESETS:
        line = [f"x{r['nav']} {r['success']:.3f} {r['fuel']:4.0f} {r['time']:5.0f}" for r in rows if (r["gain"], r["far"], r["near"], r["preset"]) == (gain, far, near, preset)]
        print(f"k {gain} d {far} n {near} {preset[:4]}", " | ".join(line))
