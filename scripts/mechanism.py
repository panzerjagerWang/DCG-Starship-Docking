# SPDX-License-Identifier: BSD-3-Clause
"""What costs the nitrogen: each law with slosh and navigation errors switched off, by thruster channel.

    ./intouch.sh scripts/mechanism.py results/mechanism.json 48 SEED [PARALLEL]
"""
from __future__ import annotations

import itertools
import json
import pathlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

dest = pathlib.Path(sys.argv[1])
N = sys.argv[2]
SEED = sys.argv[3]
PAR = int(sys.argv[4]) if len(sys.argv) > 4 else 3
law = json.loads(pathlib.Path("results/validation/final_law.json").read_text())
NOM = {"propellant": [10000.0, 60000.0]}
QUIET = {"p_floor": 0.0, "p_slope": 0.0, "v_floor": 0.0, "v_slope": 0.0, "att_deg": 0.0, "rate_deg": 0.0, "bias": 0.0, "mass": 0.0}
LAWS = {
    "default": {},
    "fixed": {"pilot": {"k_lat": law["fixed"]["k"], "deadband": law["fixed"]["d"], "deadband_near": law["fixed"]["n"], "deadband_cap": law["fixed"]["cap"]}, "guidance": {"a_brake": law["fixed"]["a"], "v_far": law["fixed"]["v"], "gate": 14.0}},
    "dcg": {"pilot": {"k_lat": law["dcg"]["k"], "deadband": law["dcg"]["d"], "deadband_near": law["dcg"]["n"], "deadband_cap": law["dcg"]["cap"], "bearing": law["dcg"]["c"]}, "guidance": {"a_brake": law["dcg"]["a"], "v_far": law["dcg"]["v"], "gate": 14.0}},
}
PLANTS = {
    "full": {},
    "no_slosh": {"physics": {"slosh": False}},
    "no_nav": {"nav": QUIET},
    "neither": {"physics": {"slosh": False}, "nav": QUIET},
}


def fly(job) -> dict:
    law, plant, preset = job
    cfg = {**LAWS[law], **PLANTS[plant], "start": NOM}
    out = subprocess.run(["./intouch.sh", "scripts/diag_anchor.py", preset, N, json.dumps(cfg), "", SEED], check=True, capture_output=True, text=True).stdout
    outcome = next(line for line in out.splitlines() if line.startswith("{"))
    total = next(line for line in out.splitlines() if line.startswith("total"))
    v = [float(x) for x in re.findall(r"[-\d.]+", total)]
    return {"law": law, "plant": plant, "preset": preset, "outcomes": outcome, "roll": v[0], "pitch": v[1], "yaw": v[2], "y": v[3], "z": v[4], "x": v[5], "total": v[6]}


with ThreadPoolExecutor(PAR) as ex:
    rows = list(ex.map(fly, itertools.product(LAWS, PLANTS, ("corridor", "final"))))
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(rows, indent=1))
for r in rows:
    print(f"{r['preset']:9s}{r['law']:8s}{r['plant']:9s} x {r['x']:6.0f} y {r['y']:5.0f} z {r['z']:5.0f} att {r['roll'] + r['pitch'] + r['yaw']:5.0f} total {r['total']:6.0f}  {r['outcomes']}")
