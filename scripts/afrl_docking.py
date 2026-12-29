# SPDX-License-Identifier: BSD-3-Clause
"""DCG and the fixed-gain law on the open AFRL docking benchmark (safe-autonomy-sims 4.2.3, gymnasium "Docking-v0").

The benchmark: a 12 kg deputy with +-1 N per Hill axis docks on a chief at the origin under Clohessy-Wiltshire
dynamics (n = 0.001027 rad/s, 1 s steps). It starts 100 to 150 m away at up to 0.8 m/s, must stay under the speed
limit 0.2 + 2 n (d - 0.5) m/s and enter the 0.2 m docking sphere under that limit within 2000 s.

The laws keep their structure from the paper: a closing profile down an approach axis (here the line of sight at the
start, the benchmark has no port), the lateral law (fixed gain, or the deferred gain c v_des / g of DCG), the velocity
loop with the free motion fed forward, and dead zones on the three thruster demands (range-split for DCG).

    python scripts/afrl_docking.py starts --seeds 0:200 --out runs/afrl/starts_val.npz
    python scripts/afrl_docking.py check --law dcg --starts runs/afrl/starts_val.npz --n 20
    python scripts/afrl_docking.py search --law dcg --starts runs/afrl/starts_val.npz --out runs/afrl/search_dcg.json
    python scripts/afrl_docking.py test --law dcg --params runs/afrl/search_dcg.json --seeds 10000:11000 --out runs/afrl/test_dcg.json
    python scripts/afrl_docking.py merge --out runs/afrl/test_dcg.json runs/afrl/test_dcg_*.json

`starts`, `check` and `test` need the benchmark installed; `search` flies an exact discretization of the same dynamics
(zero-order hold over 1 s) on starts taken from the benchmark, and `check` compares the two.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import expm

N_ORB, MASS, F_MAX, DT = 0.001027, 12.0, 1.0, 1.0
R_DOCK, R_LIMIT, T_MAX, D_MAX_OOB, V_VIOL_MAX = 0.2, 0.5, 2000, 10000.0, 5.0


def v_limit(d):
    """Speed limit of the benchmark (its formula takes a docking radius of 0.5 m)."""
    return 0.2 + 2.0 * N_ORB * (d - R_LIMIT)


def free_accel(p, v):
    """Acceleration of an unforced deputy in Hill axes (x radial, y along-track, z cross-track)."""
    n = N_ORB
    return np.stack([3 * n * n * p[:, 0] + 2 * n * v[:, 1], -2 * n * v[:, 0], -n * n * p[:, 2]], 1)


# ----------------------------------------------------------------- laws

DCG_DEFAULT = dict(law="dcg", a_b=0.001, g0=0.0, v_far=0.25, v_c=0.08, c=2.0, k_max=0.09, k_v=0.15,
                   d=0.02, w_far=6.0, w_near=2.0, g_n=15.0, d_cap=0.5, margin=0.85)
FIXED_DEFAULT = dict(law="fixed", a_b=0.001, g0=0.0, v_far=0.25, v_c=0.08, k_lat=0.06, k_v=0.15,
                     d=0.02, w_far=1.0, w_near=1.0, g_n=15.0, d_cap=0.5, margin=0.85)


class Law:
    """A guidance law for a batch of deputies; act() returns thruster demands in [-1, 1]."""

    def __init__(self, prm: dict):
        self.p = dict(DCG_DEFAULT if prm.get("law", "dcg") == "dcg" else FIXED_DEFAULT)
        self.p.update(prm)
        self.e = None

    def reset(self, p0):
        self.e = p0 / np.linalg.norm(p0, axis=1, keepdims=True)    # approach axis: line of sight at the start

    def act(self, p, v):
        q = self.p
        e = self.e
        g = np.einsum("ni,ni->n", p, e)                 # distance to go along the axis
        p_perp = p - g[:, None] * e
        rho = np.linalg.norm(p_perp, axis=1)
        d = np.linalg.norm(p, axis=1)
        v_des = np.clip(np.sqrt(2.0 * q["a_b"] * np.maximum(g - q["g0"], 0.0)), q["v_c"], q["v_far"])
        v_des = np.minimum(v_des, q["margin"] * v_limit(d))
        if q["law"] == "dcg":
            k = np.minimum(q["c"] * v_des / np.maximum(g, 0.1), q["k_max"])
        else:
            k = np.full_like(g, q["k_lat"])
        lim = np.minimum(0.02 + 0.02 * np.maximum(g, 0.0), q["v_far"])
        v_perp = -k[:, None] * p_perp
        s = np.linalg.norm(v_perp, axis=1)
        v_perp *= (np.minimum(s, lim) / np.maximum(s, 1e-12))[:, None]
        v_des = np.where(rho > 2.0 * np.maximum(0.25, 0.1 * g), np.minimum(v_des, 0.01), v_des)
        v_cmd = -v_des[:, None] * e + v_perp
        # Past the chief along the axis: head straight for it at the contact speed.
        past = g <= 0.0
        if past.any():
            v_cmd[past] = -q["v_c"] * p[past] / np.maximum(d[past], 1e-9)[:, None]
        a = q["k_v"] * (v_cmd - v) - free_accel(p, v)
        u = np.clip(MASS * a / F_MAX, -1.0, 1.0)
        w = np.where(g >= q["g_n"], q["w_far"], q["w_near"])
        D = np.minimum(q["d"] * (1.0 + np.maximum(g, 0.0) / 100.0) * w, q["d_cap"])
        return np.where(np.abs(u) < D[:, None], 0.0, u)


# ----------------------------------------------------------------- exact discretization of the benchmark

def cwh_zoh(dt=DT):
    n = N_ORB
    A = np.zeros((6, 6))
    A[0:3, 3:6] = np.eye(3)
    A[3, 0], A[3, 4], A[4, 3], A[5, 2] = 3 * n * n, 2 * n, -2 * n, -n * n
    B = np.zeros((6, 3))
    B[3:6, :] = np.eye(3) / MASS
    M = np.zeros((9, 9))
    M[:6, :6], M[:6, 6:] = A, B
    E = expm(M * dt)
    return E[:6, :6], E[:6, 6:]


def fly_replica(prm: dict, x0: np.ndarray, record=False):
    """Fly a batch of starts x0 (B, 6) with the benchmark's termination rules; returns per-start outcomes."""
    Ad, Bd = cwh_zoh()
    B = x0.shape[0]
    x = x0.copy()
    law = Law(prm)
    law.reset(x[:, :3])
    active = np.ones(B, bool)
    status = np.array(["Running"] * B, dtype=object)
    t_end = np.zeros(B)
    dv = np.zeros(B)
    viol = np.zeros(B)
    traj = [] if record else None
    for t in range(1, T_MAX + 2):
        u = law.act(x[:, :3], x[:, 3:6])
        u[~active] = 0.0
        x[active] = x[active] @ Ad.T + (u[active] * F_MAX) @ Bd.T
        dv += np.abs(u).sum(1) * F_MAX / MASS * DT * active
        if record:
            traj.append(np.concatenate([x, u], 1).copy())
        d = np.linalg.norm(x[:, :3], axis=1)
        s = np.linalg.norm(x[:, 3:6], axis=1)
        vl = v_limit(d)
        viol += np.maximum(s - vl, 0.0) * active
        dock = active & (d < R_DOCK)
        ok = dock & (s < vl)
        status[ok], status[dock & ~ok] = "Success", "Crash"
        t_end[dock] = t
        active &= ~dock
        oob = active & (d > D_MAX_OOB)
        tout = active & (t > T_MAX)
        vv = active & (viol > V_VIOL_MAX)
        status[oob] = "Out of Bounds"
        status[tout & ~oob] = "Timeout"
        status[vv & ~oob & ~tout] = "Max Velocity Violation"
        t_end[oob | tout | vv] = t
        active &= ~(oob | tout | vv)
        if not active.any():
            break
    out = dict(status=status, t=t_end, dv=dv, viol=viol)
    if record:
        out["traj"] = np.stack(traj, 1)
    return out


def summary(res, seeds=None):
    ok = res["status"] == "Success"
    s = dict(n=int(len(ok)), success=float(ok.mean()),
             dv=float(res["dv"][ok].mean()) if ok.any() else None,
             t=float(res["t"][ok].mean()) if ok.any() else None,
             viol=float(res["viol"].mean()),
             status={k: int((res["status"] == k).sum()) for k in sorted(set(res["status"]))})
    if seeds is not None:
        s["per_episode"] = dict(seed=[int(x) for x in seeds], status=[str(x) for x in res["status"]],
                                t=[float(x) for x in res["t"]], dv=[float(x) for x in res["dv"]],
                                viol=[float(x) for x in res["viol"]])
    return s


# ----------------------------------------------------------------- benchmark runs

def make_env():
    import gymnasium
    import safe_autonomy_sims.gym  # noqa: F401  (registers Docking-v0)
    return gymnasium.make("Docking-v0").unwrapped


def seed_range(spec):
    a, b = (int(x) for x in spec.split(":"))
    return np.arange(a, b)


def fly_env(act, seeds, record=0):
    """Fly the benchmark itself, one episode per seed. act(obs, first) -> action (3,)."""
    env = make_env()
    res = dict(status=[], t=[], dv=[], viol=[])
    trajs = []
    for i, sd in enumerate(seeds):
        obs, _ = env.reset(seed=int(sd))
        first, dv, rows = True, 0.0, []
        while True:
            a = np.clip(np.asarray(act(obs, first), dtype=np.float32), -1.0, 1.0)
            first = False
            obs, _, term, trunc, info = env.step(a)
            dv += float(np.abs(a).sum()) * F_MAX / MASS * DT
            if i < record:
                rows.append(np.concatenate([obs[:6], a]))
            if term or trunc:
                break
        res["status"].append(info["status"])
        res["t"].append(float(env.simulator.sim_time))
        res["dv"].append(dv)
        res["viol"].append(float(env.episode_v_violations))
        if i < record:
            trajs.append(np.array(rows))
    out = {k: np.array(v, dtype=object if k == "status" else float) for k, v in res.items()}
    return out, trajs


def law_actor(prm):
    law = Law(prm)

    def act(obs, first):
        p, v = obs[None, :3].astype(float), obs[None, 3:6].astype(float)
        if first:
            law.reset(p)
        return law.act(p, v)[0]
    return act


def starts(seeds):
    env = make_env()
    return np.array([env.reset(seed=int(s))[0][:6] for s in seeds], float)


# ----------------------------------------------------------------- search

GRID = {
    "dcg": dict(a_b=[0.0005, 0.001, 0.002], v_far=[0.15, 0.25, 0.35], v_c=[0.04, 0.08, 0.12], k_max=[0.05, 0.09],
                k_v=[0.1, 0.2, 0.5], w_far=[1.0, 3.0, 6.0, 12.0], w_near=[1.0, 2.0]),
    "fixed": dict(a_b=[0.0005, 0.001, 0.002], v_far=[0.15, 0.25, 0.35], v_c=[0.04, 0.08, 0.12],
                  k_lat=[0.005, 0.01, 0.02, 0.04, 0.06, 0.09], k_v=[0.1, 0.2, 0.5], w_far=[1.0, 3.0, 6.0, 12.0]),
}
# Second stage around the first: the first optima sat on the edges in v_far, v_c and a_b. Same size for both laws.
GRID2 = {
    "dcg": dict(a_b=[0.00025, 0.0005, 0.001], v_far=[0.08, 0.10, 0.12, 0.15], v_c=[0.10, 0.12, 0.15, 0.17],
                k_max=[0.05, 0.09, 0.15], k_v=[0.15, 0.2, 0.3], w_far=[0.5, 1.0, 2.0]),
    "fixed": dict(a_b=[0.0005, 0.001, 0.002], v_far=[0.08, 0.10, 0.12, 0.15], v_c=[0.10, 0.12, 0.15, 0.17],
                  k_lat=[0.01, 0.02, 0.03], k_v=[0.3, 0.5, 0.8], w_far=[0.5, 1.0, 2.0]),
}


# Third stage: both second optima fly a constant closing speed (v_far = v_c), and the fixed law sat on the edges in
# k_lat, k_v and the zone factor. Same size for both laws; "v" sets v_far and v_c together.
GRID3 = {
    "dcg": dict(a_b=[0.0005], v=[0.10, 0.12, 0.14], k_max=[0.06, 0.09, 0.12, 0.2], k_v=[0.1, 0.15, 0.2],
                w_far=[0.5, 1.0]),
    "fixed": dict(a_b=[0.0005], v=[0.10, 0.12, 0.14], k_lat=[0.003, 0.005, 0.0075, 0.01], k_v=[0.8, 1.2, 2.0],
                  w_far=[0.25, 0.5]),
}


# Fourth stage: past the remaining edges of the third (k_v and zones of DCG, zones of the fixed law).
GRID4 = {
    "dcg": dict(a_b=[0.0005], v=[0.12], k_max=[0.04, 0.06, 0.09], k_v=[0.07, 0.1], w_far=[0.25, 0.5]),
    "fixed": dict(a_b=[0.0005], v=[0.12], k_lat=[0.003, 0.005, 0.0075], k_v=[0.8, 1.2], w_far=[0.1, 0.25]),
}


def search(law, x0, max_fail, grid=GRID, prev=()):
    """Fly every point of the grid; the best is taken over these rows and the rows of earlier stages."""
    keys = list(grid[law])
    rows = list(prev)
    for vals in itertools.product(*(grid[law][k] for k in keys)):
        prm = dict(zip(keys, vals), law=law)
        if "v" in prm:
            prm["v_far"] = prm["v_c"] = prm.pop("v")
        if law == "fixed" or "w_near" not in prm:
            prm["w_near"] = prm["w_far"]
        r = fly_replica(prm, x0)
        s = summary(r)
        rows.append(dict(params=prm, **s))
    ok = [r for r in rows if r["n"] - r["status"].get("Success", 0) <= max_fail]
    best = min(ok, key=lambda r: (r["dv"], r["t"])) if ok else None
    return dict(rule=f"least mean delta-v over successes with at most {max_fail} failures", best=best, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["starts", "check", "search", "test", "merge"])
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--law", default="dcg")
    ap.add_argument("--seeds", default="0:200")
    ap.add_argument("--starts")
    ap.add_argument("--params")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-fail", type=int, default=2)
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--prev", help="search file of the earlier stage")
    ap.add_argument("--record", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_intermixed_args()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.cmd == "starts":
        sd = seed_range(a.seeds)
        np.savez(a.out, seeds=sd, x0=starts(sd))
    elif a.cmd == "check":
        z = np.load(a.starts)
        prm = json.load(open(a.params))["best"]["params"] if a.params else {"law": a.law}
        rep = fly_replica(prm, z["x0"][:a.n])
        env, _ = fly_env(law_actor(prm), z["seeds"][:a.n])
        for k in ("t", "dv", "viol"):
            print(k, "max |replica - benchmark| =", float(np.max(np.abs(rep[k] - env[k]))))
        print("same status:", int((rep["status"] == env["status"]).sum()), "of", a.n)
    elif a.cmd == "search":
        z = np.load(a.starts)
        prev = json.load(open(a.prev))["rows"] if a.prev else ()
        out = search(a.law, z["x0"], a.max_fail, {1: GRID, 2: GRID2, 3: GRID3, 4: GRID4}[a.stage], prev)
        json.dump(out, open(a.out, "w"), indent=1)
        b = out["best"]
        print("best", b["params"] if b else None, b and {k: b[k] for k in ("success", "dv", "t")})
    elif a.cmd == "test":
        prm = json.load(open(a.params))["best"]["params"]
        sd = seed_range(a.seeds)
        res, trajs = fly_env(law_actor(prm), sd, a.record)
        s = summary(res, sd)
        s["params"] = prm
        json.dump(s, open(a.out, "w"), indent=1)
        if trajs:
            np.savez(Path(a.out).with_suffix(".traj.npz"), *trajs)
        print({k: s[k] for k in ("success", "dv", "t", "viol", "status")})
    elif a.cmd == "merge":
        parts = [json.load(open(p)) for p in sorted(a.parts)]
        ep = {k: sum((p["per_episode"][k] for p in parts), []) for k in parts[0]["per_episode"]}
        order = np.argsort(ep["seed"])
        res = {k: np.array([ep[k][i] for i in order], dtype=object if k == "status" else float)
               for k in ("status", "t", "dv", "viol")}
        s = summary(res, [ep["seed"][i] for i in order])
        for k in ("params", "run"):
            if k in parts[0]:
                s[k] = parts[0][k]
        json.dump(s, open(a.out, "w"), indent=1)
        print({k: s[k] for k in ("n", "success", "dv", "t", "viol", "status")})
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
