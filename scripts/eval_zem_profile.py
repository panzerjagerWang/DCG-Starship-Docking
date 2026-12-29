# SPDX-License-Identifier: BSD-3-Clause
"""Test flights of family 5 of docs/test_families.md: ZEM/ZEV on the time to contact along the profile, at the
zones chosen on validation (runs/tune_zem_profile/summary.json), seeds 101 to 103, 128 flights each.

    ./intouch.sh scripts/eval_zem_profile.py runs/tune_zem_profile/summary.json runs/test 4
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

SUMMARY = json.loads(pathlib.Path(sys.argv[1]).read_text())["zem"]
OUT = pathlib.Path(sys.argv[2])
PAR = int(sys.argv[3])
ZONES = {1.0: {"deadband": 1.0, "deadband_near": 0.0, "deadband_cap": 1.0}, 3.0: {"deadband": 3.0, "deadband_near": 2.0, "deadband_cap": 0.5},
         6.0: {"deadband": 6.0, "deadband_near": 2.0, "deadband_cap": 0.5}}
NAV3 = {"p_floor": 0.06, "p_slope": 0.006, "v_floor": 0.003, "v_slope": 0.00006, "att_deg": 0.06, "rate_deg": 0.006}
ARM = {"k_lat": 0.09, **ZONES[SUMMARY["chosen_zones"]], "law": "zem", "law_params": SUMMARY["chosen"]}
JOBS = [("approach", "nominal"), ("corridor", "nominal"), ("final", "nominal"), ("corridor", "nav_x3")]


def fly(job):
    preset, cond = job
    f = OUT / f"{preset}__{cond}__zem_profile.json"
    if f.exists() and f.stat().st_size:
        return
    cfg = {"start": {"propellant": [10000.0, 60000.0]}, "guidance": {"a_brake": 0.002, "v_far": 0.25, "gate": 14.0}, "pilot": ARM}
    if cond == "nav_x3":
        cfg["nav"] = NAV3
    subprocess.run(["nice", "-n", "5", "./intouch.sh", "eval", "--preset", preset, "--baseline", "--episodes", "128", "--seeds", "101", "102", "103",
                    "--config", json.dumps(cfg), "--out", str(f)], check=True, stdout=subprocess.DEVNULL)
    print(f.name, flush=True)


OUT.mkdir(parents=True, exist_ok=True)
arms = json.loads((OUT / "arms.json").read_text())
arms["arms"]["zem_profile"] = ARM
(OUT / "arms.json").write_text(json.dumps(arms, indent=1))
with ThreadPoolExecutor(PAR) as ex:
    list(ex.map(fly, JOBS))
print("done")
