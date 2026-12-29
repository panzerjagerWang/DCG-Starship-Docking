# SPDX-License-Identifier: BSD-3-Clause
"""A floor under the nitrogen of any controller: the minimum-fuel translation of the point-mass ship.

Clohessy-Wiltshire motion in the docking frame with the port axis on the V-bar, thrust limits per
axis, the corridor cone as an inscribed octagon, no braking inside the plume zone, and contact on
the axis at the centre of the closing band. No navigation errors, no slosh, no attitude.
Each start solves one linear program.

    ./intouch.sh scripts/fuel_floor.py results/fuel_floor.json
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, lil_matrix, vstack

MU = 3.986004418e14
ALT = 410e3
N_ORB = np.sqrt(MU / (6378137.0 + ALT) ** 3)
G0 = 9.80665
ISP = 70.0
F = 900.0
AXIS_THRUSTERS = np.array([4.0, 2.0, 2.0])
DRY = 144000.0
M_S = 450000.0
E_REF = 116.7
HALF_ANGLE = np.radians(15.0)
KOS = 200.0
PLUME = 10.0
PRESETS = {"final": (15.0, 30.0, 0.6, 0.03), "corridor": (150.0, 260.0, 0.7, 0.1)}


def closing_speed(m: float) -> float:
    mu = m * M_S / (m + M_S)
    hi = min(np.sqrt(2.0 * E_REF / mu), 0.10)
    return 0.75 * hi


def dynamics(dt: float) -> tuple[np.ndarray, np.ndarray]:
    """x, y, z along the port axis (against the V-bar), cross-track, and radial (toward the Earth)."""
    n = N_ORB
    A = np.zeros((6, 6))
    A[:3, 3:] = np.eye(3)
    # Hill's equations with x against the V-bar and z toward the Earth: x'' = -2n z', z'' = 2n x' + 3n^2 z, y'' = -n^2 y.
    A[3, 5] = -2.0 * n
    A[4, 1] = -n * n
    A[5, 3] = 2.0 * n
    A[5, 2] = 3.0 * n * n
    B = np.zeros((6, 3))
    B[3:, :] = np.eye(3)
    M = expm(np.block([[A, B], [np.zeros((3, 9))]]) * dt)
    return M[:6, :6], M[:6, 6:]


def solve(p0: np.ndarray, v0: np.ndarray, m: float, T: float, dt: float) -> dict:
    Ad, Bd = dynamics(dt)
    K = int(round(T / dt))
    amax = AXIS_THRUSTERS * F / m
    # Decision variables: the states x_1..x_K, then the positive and negative accelerations.
    nx, nu = 6 * K, 6 * K
    rows, cols, vals, rhs = [], [], [], []
    row = 0
    for k in range(K):
        for i in range(6):
            rows.append(row + i)
            cols.append(6 * k + i)
            vals.append(1.0)
            if k > 0:
                for j in range(6):
                    if Ad[i, j] != 0.0:
                        rows.append(row + i)
                        cols.append(6 * (k - 1) + j)
                        vals.append(-Ad[i, j])
            for j in range(3):
                if Bd[i, j] != 0.0:
                    rows.append(row + i)
                    cols.append(nx + 6 * k + j)
                    vals.append(-Bd[i, j])
                    rows.append(row + i)
                    cols.append(nx + 6 * k + 3 + j)
                    vals.append(Bd[i, j])
        rhs.extend((Ad @ np.concatenate([p0, v0])).tolist() if k == 0 else [0.0] * 6)
        row += 6
    Aeq = csr_matrix((vals, (rows, cols)), shape=(row, nx + nu))
    # Contact: on the axis at the port plane, closing at the band centre, no lateral speed.
    vc = closing_speed(m)
    term = {6 * (K - 1) + 0: 0.0, 6 * (K - 1) + 1: 0.0, 6 * (K - 1) + 2: 0.0,
            6 * (K - 1) + 3: vc, 6 * (K - 1) + 4: 0.0, 6 * (K - 1) + 5: 0.0}
    lo = np.full(nx + nu, -np.inf)
    hi = np.full(nx + nu, np.inf)
    for i, v in term.items():
        lo[i] = hi[i] = v
    lim = np.tile(np.concatenate([amax, amax]), K)
    lo[nx:] = 0.0
    hi[nx:] = lim
    # The cone: octagon facets through the port, for every state inside the keep-out sphere.
    tan = np.tan(HALF_ANGLE) * np.cos(np.pi / 8.0)
    G = lil_matrix((8 * K + K, nx + nu))
    h = np.zeros(8 * K + K)
    r = 0
    for k in range(K):
        for a in range(8):
            c, s = np.cos(a * np.pi / 4.0), np.sin(a * np.pi / 4.0)
            G[r, 6 * k + 1] = c
            G[r, 6 * k + 2] = s
            G[r, 6 * k + 0] = tan  # y c + z s <= tan * (-x)
            r += 1
    # The plume zone: no braking while the distance to the port is under 10 m. Linear because the
    # closing distance falls monotonically on the bound: the last steps at the closing speed.
    tail = int(np.ceil(PLUME / max(vc, 1e-3) / dt))
    for k in range(max(K - tail, 0), K):
        hi[nx + 6 * k + 0 + 3] = 0.0  # negative x acceleration, the braking one when closing along +x
    G = G[:r].tocsr()
    h = h[:r]
    cost = np.zeros(nx + nu)
    cost[nx:] = dt
    res = linprog(cost, A_ub=G, b_ub=h, A_eq=Aeq, b_eq=rhs, bounds=np.stack([lo, hi], 1), method="highs")
    if res.status != 0:
        return {"ok": False}
    u = res.x[nx:].reshape(K, 6)
    dv = (u[:, :3] + u[:, 3:]).sum(0) * dt
    kg = m * dv / (ISP * G0)
    return {"ok": True, "dv": dv.tolist(), "kg": kg.tolist(), "total": float(kg.sum())}


def main():
    dest = pathlib.Path(sys.argv[1])
    extra = {"corridor": [float(t) for t in sys.argv[2].split(",")], "final": [float(t) for t in sys.argv[3].split(",")]} if len(sys.argv) > 3 else {"corridor": [], "final": []}
    out = {}
    for preset, (a, b, frac, speed) in PRESETS.items():
        for T in ((300.0, 433.0, 479.0, 800.0) if preset == "final" else (500.0, 600.0, 700.0, 849.0, 1000.0, 1130.0, 1400.0, 2000.0, 3000.0, 4000.0)) + tuple(extra[preset]):
            rng = np.random.default_rng(11)
            rows = []
            for _ in range(64):
                d = float(np.exp(rng.uniform(np.log(a), np.log(b))))
                phi = HALF_ANGLE * frac * np.sqrt(rng.uniform())
                psi = rng.uniform(0.0, 2.0 * np.pi)
                p0 = np.array([-d * np.cos(phi), d * np.sin(phi) * np.cos(psi), d * np.sin(phi) * np.sin(psi)])
                v0 = rng.normal(0.0, 1.0, 3) * min(speed, 0.01 + 0.003 * d) / np.sqrt(3.0)
                m = DRY + float(rng.uniform(10000.0, 60000.0))
                r = solve(p0, v0, m, T, 5.0)
                if r["ok"]:
                    rows.append(r)
            kg = np.array([r["kg"] for r in rows]) if rows else np.zeros((1, 3))
            out[f"{preset}_{T:.0f}"] = {"flights": len(rows), "total": float(kg.sum(1).mean()), "x": float(kg[:, 0].mean()), "y": float(kg[:, 1].mean()), "z": float(kg[:, 2].mean())}
            print(preset, T, out[f"{preset}_{T:.0f}"], flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
