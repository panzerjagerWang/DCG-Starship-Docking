# SPDX-License-Identifier: BSD-3-Clause
"""Held-out evaluation of a policy or the classical baseline: seeds never used in
training, with the contacts followed through soft capture.

    ./intouch.sh eval --preset corridor --policy runs/x/best.pt --episodes 200 --seeds 1 2 3 --out results/x.json
    ./intouch.sh eval --preset corridor --baseline --config '{"physics": {}}'     (full physics: bending and torsion on)

Reports the IDSS-envelope success rate, the rate of also passing soft capture within
the load table, each limit's use at contact, fuel, time, and the outcomes. Every
environment flies exactly one episode to its end (stopping a batch after N finished
episodes would count the short failures and cut the long flights).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

import rocket_intouch  # noqa: F401
from rocketsim.tasks import make

from .capture import CONTACT_KEYS, contact_ratios, soft_capture

LIMIT_NAMES = ("closing", "lat_rate", "lat_rate_cg", "py_rate", "roll_rate", "lateral", "py", "roll")


def policy_config(agent, config=None):
    """A policy flies with the action mapping and the guidance it was trained on."""
    trained = agent.meta.get("config") or {}
    kept = {k: trained[k] for k in ("action", "pilot", "guidance") if k in trained}
    return {**(config or {}), **kept} if kept else config


def fly_episodes(task, agent=None, seed: int = 0) -> list[dict]:
    """One episode per environment (agent None: the task's baseline), all to their end.
    The task must be built with autoreset=False."""
    obs, _ = task.reset(seed=seed)
    pilot = None
    if agent is None:
        pilot = task.baseline()
        pilot.reset()
    recs: list[dict] = []
    while not task.done.all():
        if pilot is not None:
            obs, _, _, _, info = task.step_command(lambda: pilot.command(task))
        else:
            obs, _, _, _, info = task.step(agent.act(obs))
        ep = info.get("episode")
        if ep is not None:
            for k in range(len(ep["return"])):
                recs.append({key: (val[k] if hasattr(val, "__len__") and len(val) == len(ep["return"]) else val)
                             for key, val in ep.items()})
    return recs


def run(preset, policy=None, episodes=200, seeds=(1, 2, 3), config=None) -> dict:
    per_seed, recs, caps, flights = [], [], [], []
    agent = None
    if policy:
        from rocketsim.learn.ppo import PPOAgent
        agent = PPOAgent.load(policy)
        config = policy_config(agent, config)
    for sd in seeds:
        task = make("docking", num_envs=episodes, seed=sd, preset=preset, config=config, autoreset=False)
        rs = fly_episodes(task, agent, sd)
        per_seed.append(float(np.mean([r["outcome_name"] == "success" for r in rs])))
        recs += rs
        caps += task.capture_log
        # Per flight, in environment order: the same seed gives the same start to every controller.
        for r in sorted(rs, key=lambda r: int(r["env"])):
            flights.append({"seed": sd, "env": int(r["env"]), "outcome": r["outcome_name"], "fuel": round(float(r["fuel_kg"]), 2),
                            "time": round(float(r["time"]), 1), "start_d": round(float(r["start_d"]), 2),
                            "rcs0": round(float(r["rcs0"]), 1), "rcs_end": round(float(r["rcs_end"]), 1)})
    succ = np.array([r["outcome_name"] == "success" for r in recs])
    out = {"episodes": len(recs), "success": float(succ.mean()), "per_seed": per_seed,
           "outcomes": {o: int(sum(r["outcome_name"] == o for r in recs)) for o in task.OUTCOMES}, "flights": flights}
    for key, nm in (("time", "time_s"), ("fuel_kg", "fuel_kg"), ("plume_pa", "plume_pa"), ("pulses", "pulses"), ("min_clear", "min_clear")):
        vals = np.array([r[key] for r in recs if r["outcome_name"] == "success"])
        if vals.size:
            out[nm + "_mean"] = float(vals.mean())
            out[nm + "_p95"] = float(np.percentile(vals, 95))
    bad = [r for r in recs if r["outcome_name"] == "bad_contact"]
    if bad:
        # Which limit each contact outside the envelope broke, and how the closing speed sat in its band.
        c = {k: np.array([r["c_" + k] for r in bad]) for k in CONTACT_KEYS}
        ratio = contact_ratios(c)
        out["bad_broken"] = {k: int(v) for k, v in zip(LIMIT_NAMES, (ratio > 1.0).sum(0))}
        out["bad_closing_below_band"] = int((c["closing"] < c["closing_lo"]).sum())
        out["bad_closing_above_band"] = int((c["closing"] > c["closing_hi"]).sum())
        out["bad_closing_mean"] = float(c["closing"].mean())
    good = [r for r in recs if r["outcome_name"] == "success"]
    if good:
        c = {k: np.array([r["c_" + k] for r in good]) for k in ("closing", "closing_lo", "closing_hi", "lat_rate", "lat_rate_cg",
                                                                 "py_rate", "roll_rate", "lateral", "py", "roll")}
        out["contact_mean"] = {k: float(v.mean()) for k, v in c.items()}
        out["contact_p95"] = {k: float(np.percentile(v, 95)) for k, v in c.items()}
    if caps:
        st = task.station
        n = sum(len(c["m1"]) for c in caps)
        keys = ("m1", "I1", "L1", "p", "v", "e", "w", "good")
        cat = {k: np.concatenate([c[k] for c in caps]) for k in keys}
        l2 = np.diag([-1.0, 1.0, -1.0]) @ st.port_b
        state = {**cat, "m2": st.p.mass, "I2": st.p.inertia, "l2": l2}
        cap = soft_capture(state)
        g = cat["good"]
        out["contacts"] = int(n)
        out["captured_of_good"] = float(cap["captured"][g].mean()) if g.any() else 0.0
        out["captured_rate"] = float(out["success"] * out["captured_of_good"])
        for k in ("compression", "tension", "shear", "bending", "axial", "lateral"):
            if g.any():
                out["peak_" + k] = float(np.percentile(cap[k][g], 95))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="final")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--episodes", type=int, default=200, help="per seed (one batch of this size)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    res = run(a.preset, None if a.baseline else a.policy, a.episodes, a.seeds, json.loads(a.config) if a.config else None)
    res.update(preset=a.preset, policy=a.policy or "baseline", config=a.config, wall_s=round(time.time() - t0, 1))
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)


if __name__ == "__main__":
    main()
