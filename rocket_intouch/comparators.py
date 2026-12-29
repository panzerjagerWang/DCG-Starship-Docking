# SPDX-License-Identifier: BSD-3-Clause
"""Comparison laws of the paper: other lateral laws on the closing profile, the inner loops, the dead zones,
the navigation and the thrusters of DCG. Each one replaces ``DockingPilot.lateral`` and nothing else.

    "law": "two_level"  low gain far from the port and the full gain near it, the fuel saver of the Shuttle's
                        expert system (Hiers and Olszewski 1991); params k_far, k_near, g_switch
    "law": "zem"        Zero-Effort-Miss/Zero-Effort-Velocity feedback to zero lateral offset and speed at contact
                        (Ahn et al. 2019, Furfaro et al. 2016); params t_min, tgo ("range": the time-to-go of DCG,
                        "profile": the time to contact along the closing profile)
    "law": "mpc"        receding-horizon minimum-fuel plan of the lateral motion, a linear program over the time to
                        contact with the approach cone, re-solved every t_replan seconds (Breger and How 2008,
                        Di Cairano et al. 2012); params t_replan, nodes, t_min, a_frac

The acceleration laws integrate their acceleration into the velocity setpoint of the shared velocity loop each control
step, v_ref <- v_ref + a dt, and feed back the navigated position and this setpoint. A command anchored to the measured
velocity (v + a / k_v) leaves a velocity error smaller than the dead zones, so the free drift that the zones let through
would never be corrected (smoke runs of 2026-11-19: 29 of 32 flights left the cone under ZEM/ZEV, 32 of 32 timed out
under the plan).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from .baseline import DockingPilot

T_MIN = 2.0 / 0.09      # time-to-go where the gain of DCG meets its limit (c / k_max) [s]


class TwoLevelPilot(DockingPilot):
    def __init__(self, inner, k_far=0.01, k_near=0.09, g_switch=30.0):
        super().__init__(k_lat=k_near, inner=inner)
        self.k_far, self.k_near, self.g_switch = k_far, k_near, g_switch

    def lateral(self, task, n, gap, v_x, lim):
        k = np.where(gap >= self.g_switch, self.k_far, self.k_near)[:, None]
        return np.clip(-k * n.get("pf", n["pd"])[:, 1:], -lim[:, None], lim[:, None])


class AccelPilot(DockingPilot):
    """A lateral law that sets an acceleration, flown through the velocity setpoint v_ref."""

    def __init__(self, inner, N):
        super().__init__(inner=inner)
        self.v_ref = np.zeros((N, 2))
        self.live = np.zeros(N, dtype=bool)

    def reset(self, mask=None):
        super().reset(mask)
        self.live[slice(None) if mask is None else mask] = False

    def accel(self, task, n, gap, v_x, p, inside):
        raise NotImplementedError

    def lateral(self, task, n, gap, v_x, lim):
        p, v = n.get("pf", n["pd"])[:, 1:], n["vd"][:, 1:]
        co = task.cfg["corridor"]
        inside = (gap > 0.0) & (np.hypot(p[:, 0], p[:, 1]) <= task.cone_radius(gap)) & (gap < co["entrance"] + 20.0)
        # Outside the corridor the shared guidance flies; the setpoint starts from the measured velocity on entry.
        start = inside & ~self.live
        self.v_ref[start] = v[start]
        self.live = inside
        a = self.accel(task, n, gap, v_x, p, inside)
        dt = task.sim.dt * task.decimation
        self.v_ref = np.where(inside[:, None], np.clip(self.v_ref + a * dt, -lim[:, None], lim[:, None]), v)
        return self.v_ref.copy()


def profile_time_to_go(task, gap, mass):
    """Time to contact along the closing profile from the distance gap, and the profile's distance and time grids."""
    s = np.linspace(0.0, 1.0, 201)
    g = gap[:, None] * s[None, :]
    v = task.v_des(g.ravel(), np.repeat(mass, s.size)).reshape(g.shape)
    cum = np.concatenate([np.zeros((gap.size, 1)), np.cumsum(0.5 * (1.0 / v[:, 1:] + 1.0 / v[:, :-1]) * np.diff(g, axis=1), 1)], 1)
    return cum[:, -1], g, cum


class ZemZevPilot(AccelPilot):
    """tgo "range": distance over the closing speed of the profile, the time-to-go of DCG; "profile": the time to contact
    along the profile, which the braking makes longer."""

    def __init__(self, inner, N, t_min=T_MIN, tgo="range"):
        super().__init__(inner, N)
        self.t_min, self.tgo = t_min, tgo

    def accel(self, task, n, gap, v_x, p, inside):
        if self.tgo == "profile":
            t = profile_time_to_go(task, np.maximum(gap, 1e-3), n["mass"])[0]
        else:
            t = gap / np.maximum(v_x, 1e-3)
        t = np.maximum(t, self.t_min)[:, None]
        return -6.0 * p / t ** 2 - 4.0 * self.v_ref / t


class MpcPilot(AccelPilot):
    """The plan: per-axis accelerations u_i, constant over K equal segments of the time to contact; positions at the
    segment ends inside an octagon in the approach cone (soft, heavily weighted); offset and speed zero at contact
    (soft); |u| below a share of the per-axis thrust; minimum sum of |u| dt. It starts from the navigated position and
    the velocity setpoint. Between plans the law flies the acceleration of the current segment."""

    W_CONE, W_END, V_END = 10.0, 10.0, 50.0

    def __init__(self, inner, N, t_replan=10.0, nodes=20, t_min=T_MIN, a_frac=0.5):
        super().__init__(inner, N)
        self.t_replan, self.K, self.t_min, self.a_frac = t_replan, int(nodes), t_min, a_frac
        self.t0 = np.full(N, -1e9)
        self.plan_u = np.zeros((N, self.K, 2))
        self.dt = np.ones(N)
        self.solves = 0

    def reset(self, mask=None):
        super().reset(mask)
        self.t0[slice(None) if mask is None else mask] = -1e9

    def time_to_go(self, task, gap, mass):
        return profile_time_to_go(task, gap, mass)

    def plan(self, p0, v0, T, g_nodes, a_max):
        K = self.K
        dt = T / K
        t = dt * np.arange(1, K + 1)                    # segment ends
        ti = dt * np.arange(K)                          # segment starts
        G = np.where(ti[None, :] < t[:, None], dt * (t[:, None] - ti[None, :] - 0.5 * dt), 0.0)   # (K, K)
        nv = 4 * K + K + 1                              # u+ y, u- y, u+ z, u- z, cone slack per node, end slack
        c = np.concatenate([np.full(4 * K, dt), np.full(K, self.W_CONE), [self.W_END]])
        rows, rhs = [], []
        R = np.cos(np.pi / 8.0) * 0.9 * g_nodes         # octagon inscribed in 0.9 of the cone
        for m in range(8):
            cy, cz = np.cos(m * np.pi / 4.0), np.sin(m * np.pi / 4.0)
            A = np.zeros((K - 1, nv))
            A[:, 0:K] = cy * G[:-1]
            A[:, K:2 * K] = -cy * G[:-1]
            A[:, 2 * K:3 * K] = cz * G[:-1]
            A[:, 3 * K:4 * K] = -cz * G[:-1]
            A[np.arange(K - 1), 4 * K + np.arange(K - 1)] = -1.0
            rows.append(A)
            rhs.append(R[:-1] - cy * (p0[0] + v0[0] * t[:-1]) - cz * (p0[1] + v0[1] * t[:-1]))
        for ax in (0, 1):
            for sgn in (1.0, -1.0):
                A = np.zeros((1, nv))
                A[0, 2 * ax * K:(2 * ax + 1) * K] = sgn * G[-1]
                A[0, (2 * ax + 1) * K:(2 * ax + 2) * K] = -sgn * G[-1]
                A[0, -1] = -1.0
                rows.append(A)
                rhs.append([-sgn * (p0[ax] + v0[ax] * T)])
                A = np.zeros((1, nv))
                A[0, 2 * ax * K:(2 * ax + 1) * K] = sgn * dt * self.V_END
                A[0, (2 * ax + 1) * K:(2 * ax + 2) * K] = -sgn * dt * self.V_END
                A[0, -1] = -1.0
                rows.append(A)
                rhs.append([-sgn * v0[ax] * self.V_END])
        bounds = [(0.0, a_max)] * (4 * K) + [(0.0, None)] * (K + 1)
        r = linprog(c, A_ub=np.vstack(rows), b_ub=np.concatenate([np.ravel(x) for x in rhs]), bounds=bounds, method="highs")
        self.solves += 1
        if r.status != 0:
            return None, dt
        x = r.x
        return np.stack([x[0:K] - x[K:2 * K], x[2 * K:3 * K] - x[3 * K:4 * K]], 1), dt

    def accel(self, task, n, gap, v_x, p, inside):
        now = task.sim.t
        co = task.cfg["corridor"]
        due = inside & ((now - self.t0 >= self.t_replan - 1e-6) | (self.t0 < -1e8))
        if due.any():
            idx = np.nonzero(due)[0]
            T, g, cum = self.time_to_go(task, gap[idx], n["mass"][idx])
            a_max = self.a_frac * 2.0 * task.F_rcs / n["mass"][idx]
            for j, e in enumerate(idx):
                Tj = max(T[j], self.t_min)
                t_nodes = Tj / self.K * np.arange(1, self.K + 1)
                # distance left at each segment end: the profile's time runs from the port outward
                g_nodes = np.interp(T[j] - np.minimum(t_nodes, T[j]), cum[j], g[j])
                r_nodes = np.maximum(np.tan(np.radians(co["half_angle_deg"])) * g_nodes, co["min_radius"])
                u, dt = self.plan(p[e], self.v_ref[e], Tj, r_nodes, a_max[j])
                if u is None:
                    continue
                self.t0[e], self.plan_u[e], self.dt[e] = now[e], u, dt
        k = np.clip(((now - self.t0) // self.dt).astype(int), 0, self.K - 1)
        a = self.plan_u[np.arange(len(k)), k]
        # A plan older than its horizon, or none at all, adds nothing.
        return np.where((inside & (now - self.t0 < self.K * self.dt))[:, None], a, 0.0)


def make_pilot(law: str, params: dict, task) -> DockingPilot:
    if law == "two_level":
        return TwoLevelPilot(task.inner, **params)
    if law == "zem":
        return ZemZevPilot(task.inner, task.N, **params)
    if law == "mpc":
        return MpcPilot(task.inner, task.N, **params)
    raise ValueError(f"unknown law {law!r}")
