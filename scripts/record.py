# SPDX-License-Identifier: BSD-3-Clause
"""Record docking flights to an .npz (one sample per control step, per environment).

    ./intouch.sh scripts/record.py --preset final --policy runs/x/best.pt --envs 8 --out runs/x/traj.npz
    ./intouch.sh scripts/record.py --preset final --baseline --envs 8 --out runs/base/traj.npz
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import rocket_intouch  # noqa: F401
from rocketsim.tasks import make


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="final")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    config = json.loads(a.config) if a.config else None
    agent = pilot = None
    if not a.baseline:
        from rocket_intouch.evaluate import policy_config
        from rocketsim.learn.ppo import PPOAgent
        agent = PPOAgent.load(a.policy)
        config = policy_config(agent, config)
    task = make("docking", num_envs=a.envs, seed=a.seed, preset=a.preset, autoreset=False, config=config)
    obs, _ = task.reset(seed=a.seed)
    if a.baseline:
        pilot = task.baseline()
        pilot.reset()
    keys = ("t", "pd", "vd", "e", "wd", "fuel", "rel_lv", "u", "alive", "q_rel", "gap", "rho", "vdes", "mass")
    log = {k: [] for k in keys}
    from rocketsim.mathx import quat_conj, quat_mul
    while not task.done.all():
        if pilot is not None:
            obs, *_ = task.step_command(lambda: pilot.command(task))
            u = pilot.u
        else:
            obs, *_ = task.step(agent.act(obs))
            u = task.u
        g = task._geometry()
        st = task.station
        log["t"].append(task.sim.t.copy())
        log["pd"].append(g["pd"])
        log["vd"].append(g["vd"])
        log["e"].append(g["e"])
        log["wd"].append(g["wd"])
        log["fuel"].append(task.rcs0 - task.sim.rcs_prop.sum(1))
        log["rel_lv"].append(np.einsum("nji,nj->ni", st.R_lv, g["rel"]))
        log["u"].append(u.copy())
        log["alive"].append(~task.done)
        log["q_rel"].append(quat_mul(quat_conj(st.q_d), task.sim.q))
        log["gap"].append(g["gap"])
        log["rho"].append(g["rho"])
        log["vdes"].append(task.v_des(g["gap"], g["mass"]))
        log["mass"].append(g["mass"])
    data = {k: np.array(v) for k, v in log.items()}
    data["outcome"] = task.outcome.copy()
    data["outcomes"] = np.array(task.OUTCOMES)
    data["L"] = g["L"][:, 0]
    np.savez_compressed(a.out, **data)
    print(a.out, {k: int((task.outcome == i).sum()) for i, k in enumerate(task.OUTCOMES)})


if __name__ == "__main__":
    main()
