# SPDX-License-Identifier: BSD-3-Clause
"""A finer look at the fixed gain under the selection rule of the proposed law, and its longest approaches.

    ./intouch.sh scripts/tune_fixed_fine.py runs/tune_fixed2 5
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

OUT = pathlib.Path(sys.argv[1])
PAR = int(sys.argv[2])
NOM = {"propellant": [10000.0, 60000.0]}
JOBS = [(k, far, near, nav, preset) for k in (0.03,) for far, near in ((1.5, 0.0), (3.0, 2.0), (4.0, 2.0)) for nav in (0.0, 1.0) for preset in ("final", "corridor")]
JOBS += [(k, 3.0, 2.0, nav, "approach") for k in (0.03, 0.04) for nav in (0.0, 1.0)]
JOBS += [(0.03, 1.5, 0.0, nav, "approach") for nav in (0.0, 1.0)]


def scaled(k: float) -> dict:
    return {"p_floor": 0.02 * k, "p_slope": 0.002 * k, "v_floor": 0.001 * k, "v_slope": 0.00002 * k, "att_deg": 0.02 * k, "rate_deg": 0.002 * k}


def fly(job) -> dict:
    gain, far, near, k, preset = job
    f = OUT / f"{preset}__nav{k}__k{gain}_d{far}_n{near}.json"
    if not f.exists() or not f.stat().st_size:
        cfg = {"pilot": {"k_lat": gain, "deadband": far, "deadband_near": near, "deadband_cap": 0.5, "bearing": 0.0},
               "guidance": {"a_brake": 0.002, "v_far": 0.25, "gate": 14.0}, "start": NOM, "nav": scaled(k)}
        subprocess.run(["./intouch.sh", "eval", "--preset", preset, "--baseline", "--episodes", "96", "--seeds", "11", "12",
                        "--config", json.dumps(cfg), "--out", str(f)], check=True, stdout=subprocess.DEVNULL)
    r = json.loads(f.read_text())
    return {"gain": gain, "far": far, "near": near, "nav": k, "preset": preset, "success": r["success"], "fuel": r.get("fuel_kg_mean", 0.0), "time": r.get("time_s_mean", 0.0)}


OUT.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(PAR) as ex:
    rows = list(ex.map(fly, JOBS))
(OUT / "summary.json").write_text(json.dumps(rows, indent=1))
for r in rows:
    print(f"k {r['gain']} d {r['far']} n {r['near']} {r['preset'][:4]} x{r['nav']} {r['success']:.3f} {r['fuel']:4.0f} {r['time']:5.0f}")
