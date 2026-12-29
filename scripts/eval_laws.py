# SPDX-License-Identifier: BSD-3-Clause
"""Test flights of families 1 to 3 of docs/test_families.md on seeds 101, 102, 103 (128 flights each).

    ./intouch.sh scripts/eval_laws.py results/laws/tune_summary.json runs/test 10

Each comparison law flies at the setting chosen on validation, frozen. Finished files are not run again.
Output: OUT/<preset>__<condition>__<arm>.json in the format of rocket_intouch.evaluate.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

SUMMARY = json.loads(pathlib.Path(sys.argv[1]).read_text())
OUT = pathlib.Path(sys.argv[2])
PAR = int(sys.argv[3])
NOM = {"propellant": [10000.0, 60000.0]}
GUIDE = {"a_brake": 0.002, "v_far": 0.25, "gate": 14.0}
ZONES = {1.0: {"deadband": 1.0, "deadband_near": 0.0, "deadband_cap": 1.0}, 3.0: {"deadband": 3.0, "deadband_near": 2.0, "deadband_cap": 0.5},
         6.0: {"deadband": 6.0, "deadband_near": 2.0, "deadband_cap": 0.5}}
NAV3 = {"p_floor": 0.06, "p_slope": 0.006, "v_floor": 0.003, "v_slope": 0.00006, "att_deg": 0.06, "rate_deg": 0.006}


def pilot(law: str, z: float) -> dict:
    if law == "fixed":
        return {"k_lat": 0.04, "bearing": 0.0, **ZONES[z]}
    s = SUMMARY[law]
    return {"k_lat": 0.09, **ZONES[z], "law": law, "law_params": s["chosen"]}


ARMS = {}
for law in ("two_level", "zem", "mpc"):
    ARMS[law] = pilot(law, SUMMARY[law]["chosen_zones"])                    # family 1 and 2
for law in ("fixed", "two_level", "zem", "mpc"):
    for z, nm in ((1.0, "uni"), (6.0, "split")):
        ARMS[f"{law}_{nm}"] = pilot(law, z)                                  # family 3
JOBS = [(p, "nominal", a) for a in ARMS for p in ("approach", "corridor", "final")]
JOBS += [("corridor", "nav_x3", law) for law in ("two_level", "zem", "mpc")]
# An arm identical to another one is flown once, under the family 1 name.
same = {a: b for a in ARMS for b in ("two_level", "zem", "mpc") if a != b and a.startswith(b) and ARMS[a] == ARMS[b]}
JOBS = [j for j in JOBS if j[2] not in same]


def fly(job):
    preset, cond, arm = job
    f = OUT / f"{preset}__{cond}__{arm}.json"
    if f.exists() and f.stat().st_size:
        return
    cfg = {"start": NOM, "guidance": GUIDE, "pilot": ARMS[arm]}
    if cond == "nav_x3":
        cfg["nav"] = NAV3
    subprocess.run(["nice", "-n", "5", "./intouch.sh", "eval", "--preset", preset, "--baseline", "--episodes", "128", "--seeds", "101", "102", "103",
                    "--config", json.dumps(cfg), "--out", str(f)], check=True, stdout=subprocess.DEVNULL)
    print(f.name, flush=True)


OUT.mkdir(parents=True, exist_ok=True)
(OUT / "arms.json").write_text(json.dumps({"arms": ARMS, "same_as": same}, indent=1))
with ThreadPoolExecutor(PAR) as ex:
    list(ex.map(fly, JOBS))
print("done", len(JOBS))
