# SPDX-License-Identifier: BSD-3-Clause
"""Check the lateral bound of Proposition 1 on logged DCG flights.

    ./intouch.sh scripts/bound_check.py results/laws/theory_check.json [PRESET] [SEED] [FLIGHTS]

Re-flies DCG (the frozen law of results/validation/final_law.json) from PRESET (default corridor) on test seed SEED (101) with
FLIGHTS environments (128, the batch of the test runs, so the flights are those of the paper) and records every control
step: true and navigated ring position, true lateral velocity, the lateral command, distance, closing speed and gain.

While the lateral command is the law's own, v_cmd = -k p_hat, the offset obeys dp/dt = -k (p + delta) + eps, where
delta = p_hat - p is the navigation error and eps = v_perp - v_cmd the tracking error left by the dead zones and the
velocity loop. With lambda = ln(g_i / g) and dg/dt = -v_x this is dp/dlambda = -c_e (p + delta) + (g / v_x) eps,
c_e = k g / v_x, the form of Proposition 1. The comparison lemma on V = |p|^2 / 2 gives |p| <= B with
dB/dt = -k B + k |delta| + |eps|, B(t_0) = |p(t_0)|, which needs no monotone distance (the ship may move outward in its
first seconds). The script integrates B from the first step on which the command is the law's own (inside the cone,
nearer than the entrance branch, not clipped) and counts the steps with |p| > B, allowing the motion of one step.
It also evaluates the closed form of the proposition with the constants beta, beta_0 and mu measured on each flight,
and the navigation part of the lateral command k |delta| at distances above 20 m against fixed gains of 0.04 and 0.06.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

import rocket_intouch  # noqa: F401
from rocket_intouch.baseline import DockingPilot
from rocketsim.tasks import make

OUT = pathlib.Path(sys.argv[1])
PRESET = sys.argv[2] if len(sys.argv) > 2 else "corridor"
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 101
FLIGHTS = int(sys.argv[4]) if len(sys.argv) > 4 else 128
LAW = json.loads(pathlib.Path("results/validation/final_law.json").read_text())["dcg"]
CFG = {"start": {"propellant": [10000.0, 60000.0]}, "guidance": {"a_brake": LAW["a"], "v_far": LAW["v"], "gate": 14.0},
       "pilot": {"k_lat": LAW["k"], "deadband": LAW["d"], "deadband_near": LAW["n"], "bearing": LAW["c"], "deadband_cap": LAW["cap"]}}


class Logged(DockingPilot):
    def __init__(self, base, task):
        super().__init__(k_lat=base.k_lat, inner=base.inner, bearing=base.bearing)
        self.rows = [[] for _ in range(task.N)]

    def control(self, task):
        g = task._geometry()
        n = task.nav(g)
        v = self.guidance(task, g, n)
        gap_hat = -n["pd"][:, 0]
        v_x = task.v_des(np.maximum(gap_hat, 0.0), n["mass"])
        k = np.minimum(self.bearing * v_x / np.maximum(gap_hat, 0.1), self.k_lat)
        live = ~task.done
        for e in np.nonzero(live)[0]:
            self.rows[e].append([task.sim.t[e], -g["pd"][e, 0], g["pd"][e, 1], g["pd"][e, 2], n["pd"][e, 1], n["pd"][e, 2],
                                 g["vd"][e, 0], g["vd"][e, 1], g["vd"][e, 2], v[e, 1], v[e, 2], k[e], v_x[e]])
        return self.inner.track(task, g, n, v)


task = make("docking", num_envs=FLIGHTS, seed=SEED, preset=PRESET, config=CFG, autoreset=False)
task.reset(seed=SEED)
pilot = Logged(task.baseline(), task)
pilot.reset()
outcome = {}
while not task.done.all():
    _, _, _, _, info = task.step_command(lambda: pilot.command(task))
    ep = info.get("episode")
    if ep is not None:
        for j, e in enumerate(ep["env"]):
            outcome[int(e)] = ep["outcome_name"][j]

c = LAW["c"]
flights, worst, viol, n_steps = [], [], 0, 0
cmd_dcg, cmd_fixed = [], {0.04: [], 0.06: []}
for e, rows in enumerate(pilot.rows):
    a = np.array(rows)
    t, g, py, pz, hy, hz, vx, vy, vz, cy, cz, k, vdes = a.T
    own = (np.abs(cy + k * hy) < 1e-9) & (np.abs(cz + k * hz) < 1e-9)
    # the longest run of steps on the law's own command (a ship may leave the cone briefly and fly the entrance branch)
    edges = np.flatnonzero(np.diff(np.r_[0, own.astype(int), 0]))
    runs = list(zip(edges[::2], edges[1::2]))
    i0, i1 = max(runs, key=lambda r: r[1] - r[0]) if runs else (0, 0)
    if i1 - i0 < 10:
        continue
    sl = slice(i0, i1)
    p = np.hypot(py, pz)[sl]
    delta = np.hypot(hy - py, hz - pz)[sl]
    eps = np.hypot(vy - cy, vz - cz)[sl]
    tt, gg, kk = t[sl], g[sl], k[sl]
    B = np.empty_like(p)
    B[0] = p[0]
    for m in range(1, len(p)):
        dt, km = tt[m] - tt[m - 1], kk[m - 1]
        inp = km * delta[m - 1] + eps[m - 1]
        B[m] = B[m - 1] * np.exp(-km * dt) + inp / km * (1.0 - np.exp(-km * dt))
    step = np.abs(np.diff(p, prepend=p[0]))
    bad = p > B + step + 1e-6
    viol += int(bad.sum())
    n_steps += len(p)
    # constants of the closed form for this flight (distance above the gain limit and above 0.5 m)
    dom = (kk < LAW["k"] - 1e-9) & (gg > 0.5) & (np.r_[True, np.diff(gg) <= 0.0])
    beta0 = 0.06
    beta = float(np.max(np.maximum(delta[dom] - beta0, 0.0) / gg[dom])) if dom.any() else 0.0
    mu = float(np.max(eps[dom] / vdes[sl][dom])) if dom.any() else 0.0
    g0 = gg[dom][0] if dom.any() else gg[0]
    p0 = p[dom][0] if dom.any() else p[0]
    closed = p0 * (gg / g0) ** c + (c * beta + mu) / (c - 1.0) * gg + beta0
    flights.append({"env": e, "outcome": outcome.get(e), "t_start": float(tt[0]), "runs": len(runs), "own_share": float(own.mean()), "g0": float(gg[0]), "p0": float(p[0]), "steps": int(len(p)),
                    "violations": int(bad.sum()), "max_ratio": float(np.max(p / np.maximum(B, 1e-9))),
                    "max_ratio_closed": float(np.max((p / closed)[dom])) if dom.any() else None, "beta": beta, "mu": mu,
                    "p_end": float(p[-1]), "B_end": float(B[-1]), "g_end": float(gg[-1])})
    worst.append(float(np.max(p / np.maximum(B, 1e-9))))
    far = gg > 20.0
    cmd_dcg += list((kk * delta)[far])
    for kf in cmd_fixed:
        cmd_fixed[kf] += list((kf * delta)[far])

res = {"preset": PRESET, "seed": SEED, "flights": len(flights), "skipped": [e for e in range(len(pilot.rows)) if e not in {f["env"] for f in flights}], "steps": n_steps, "violations": viol,
       "flights_inside": int(sum(f["violations"] == 0 for f in flights)),
       "median_max_ratio": float(np.median(worst)), "max_max_ratio": float(np.max(worst)),
       "flights_inside_closed": int(sum(f["max_ratio_closed"] is not None and f["max_ratio_closed"] <= 1.0 for f in flights)),
       "p_end_median": float(np.median([f["p_end"] for f in flights])), "B_end_median": float(np.median([f["B_end"] for f in flights])),
       "cmd_nav_mm_s": {"dcg_median": 1e3 * float(np.median(cmd_dcg)), "dcg_p95": 1e3 * float(np.percentile(cmd_dcg, 95)),
                        **{f"fixed_{kf}_median": 1e3 * float(np.median(v)) for kf, v in cmd_fixed.items()},
                        **{f"fixed_{kf}_p95": 1e3 * float(np.percentile(v, 95)) for kf, v in cmd_fixed.items()}},
       "per_flight": flights}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "per_flight"}, indent=1))
