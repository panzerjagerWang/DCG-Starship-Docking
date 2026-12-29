# SPDX-License-Identifier: BSD-3-Clause
"""Record one docking flight as a scene file for the RocketSim orbit viewer (/viewer?orbit=1&episode=...).

    ./intouch.sh scripts/record_scene.py --preset corridor --seed 101 --envs 96 --env 0 --config '{...}' \\
        --key dcg --check results/traj_dcg.npz --out runs/scene/dock_dcg.json

All environments fly as in scripts/record.py, so environment ``env`` repeats the logged flight of the same seed;
``--check`` compares its time, fuel and ring path with that log. One frame per control step, for the environment:
  * t, the ring position pd and velocity vd in the docking frame, the attitude q_rel (body to docking frame),
    fuel used, mass, gap to the port plane, radial offset rho, the six channel demands u;
  * jets: the RCS command of each physics sub-step (roll, pitch, yaw, x, y, z);
  * forces on the ship in the docking frame [N], averaged over the sub-steps of the control step: rcs, slosh
    (the propellant's reaction on the tank), drag (the residual atmosphere, the task's extra acceleration), gravity
    (mass times the gravitational acceleration) and contact; com, the centre of mass from the nose ring in body axes.
geo, the station's latitude, longitude and heading; plus the direction to the Earth's centre in the docking frame.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

import rocket_intouch  # noqa: F401
from rocket_intouch.docking import SHIP_BALLISTIC
from rocketsim.mathx import cross, quat_conj, quat_mul, quat_rotate, quat_rotate_inv
from rocketsim.tasks import make


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="corridor")
    ap.add_argument("--envs", type=int, default=96)
    ap.add_argument("--env", type=int, default=0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--config", default=None)
    ap.add_argument("--key", required=True)
    ap.add_argument("--check", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    task = make("docking", num_envs=a.envs, seed=a.seed, preset=a.preset, autoreset=False,
                config=json.loads(a.config) if a.config else None)
    task.reset(seed=a.seed)
    pilot = task.baseline()
    pilot.reset()
    i, sim, st = a.env, task.sim, task.station
    om = np.array([0.0, 0.0, task.world.body.rotation_rate])     # the air turns with the Earth (the task's drag)
    acc = {k: np.zeros(3) for k in ("rcs", "slosh", "drag", "gravity", "contact")}
    sub = {"n": 0, "jets": []}

    def to_dock_body(v):            # body vector of environment i to the docking frame
        return quat_rotate(quat_mul(quat_conj(st.q_d[i:i + 1]), sim.q[i:i + 1]), v[None])[0]

    def to_dock_world(v):           # inertial vector to the docking frame
        return quat_rotate_inv(st.q_d[i:i + 1], v[None])[0]

    def hook(task_, kind, mask):
        if kind != "step":
            return
        d = sim.diag
        m = float(d["mass"][i])
        acc["rcs"] += to_dock_body(d["F_rcs"][i])
        if "F_slosh" in d:
            acc["slosh"] += to_dock_body(d["F_slosh"][i])
        vr = sim.v[i] - cross(om, sim.r[i])
        acc["drag"] += to_dock_world(-m * 0.5 * task.rho[i] / SHIP_BALLISTIC * np.linalg.norm(vr) * vr)
        acc["gravity"] += to_dock_world(m * d["gravity"][i])
        if "F_contact" in d:
            acc["contact"] += to_dock_world(d["F_contact"][i])
        sub["jets"].append([int(round(x)) for x in sim.cmd_rcs[i]])
        sub["n"] += 1

    def geo():                      # the station's latitude, longitude (theta0 = 0, no epoch) and heading [deg]
        w = task.world
        rf = w.to_fixed(st.r[i:i + 1], sim.t[i:i + 1])[0]
        vf = w.to_fixed(st.v[i:i + 1], sim.t[i:i + 1])[0] - cross(om, rf)
        lat, lon = np.arcsin(rf[2] / np.linalg.norm(rf)), np.arctan2(rf[1], rf[0])
        east = np.array([-np.sin(lon), np.cos(lon), 0.0])
        north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
        return np.degrees([lat, lon, np.arctan2(vf @ east, vf @ north)]).round(5).tolist()

    task.recorders.append(hook)
    frames = []
    while not task.done[i]:
        task.step_command(lambda: pilot.command(task))
        g = task._geometry()
        n = max(sub["n"], 1)
        frames.append({
            "t": float(sim.t[i]), "pd": g["pd"][i].round(4).tolist(), "vd": g["vd"][i].round(5).tolist(),
            "q_rel": quat_mul(quat_conj(st.q_d[i:i + 1]), sim.q[i:i + 1])[0].round(7).tolist(),
            "fuel": float(task.rcs0[i] - sim.rcs_prop[i].sum()), "mass": float(g["mass"][i]),
            "gap": float(g["gap"][i]), "rho": float(g["rho"][i]), "u": pilot.u[i].round(4).tolist(),
            "jets": sub["jets"], "forces": {k: (v / n).round(3).tolist() for k, v in acc.items()},
            "geo": geo(), "com": (sim.diag["cm"][i] - np.array([task.s_ring, 0.0, 0.0])).round(3).tolist(),
        })
        for v in acc.values():
            v[:] = 0.0
        sub["n"], sub["jets"] = 0, []
    r0 = st.r[i] if st.r.ndim == 2 else st.r
    meta = {"kind": "orbit_docking", "key": a.key, "preset": a.preset, "seed": a.seed, "env": a.env,
            "outcome": task.OUTCOMES[int(task.outcome[i])], "dt": float(sim.dt), "decimation": int(task.decimation),
            "earth_dir": to_dock_world(-r0 / np.linalg.norm(r0)).round(6).tolist(),
            "s_ring": task.s_ring, "R_ship": task.R_ship, "channels": ["roll", "pitch", "yaw", "x", "y", "z"]}
    if a.check:
        ref = np.load(a.check)
        alive = ref["alive"][:, i]
        k = int(alive.sum()) - 1
        n = min(len(frames), k + 1)
        dp = max(float(np.abs(np.array(frames[j]["pd"]) - ref["pd"][j, i]).max()) for j in range(n))
        meta["check"] = {"t_end": frames[-1]["t"], "t_end_log": float(ref["t"][k, i]), "fuel": frames[-1]["fuel"],
                         "fuel_log": float(ref["fuel"][k, i]), "max_ring_diff_m": dp, "frames": len(frames), "log_rows": k + 1}
        print("check", meta["check"])
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "frames": frames}, separators=(",", ":")))
    print(out, meta["outcome"], len(frames), "frames")


if __name__ == "__main__":
    main()
