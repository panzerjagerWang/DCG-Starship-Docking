# SPDX-License-Identifier: BSD-3-Clause
"""Classical reference for the docking task: hand-written guidance along the task's
closing profile, on the same inner loops, navigation and on/off thrusters as a policy.

Outside the corridor the guidance heads for the corridor's entrance, sliding along the
keep-out sphere when the straight line would cross it.
"""
from __future__ import annotations

import numpy as np

from rocketsim.mathx import unit
from rocketsim.sim.simulator import Command

from .control import InnerLoop


class DockingPilot:
    def __init__(self, k_lat: float = 0.06, inner: InnerLoop | None = None, bearing: float = 0.0):
        self.k_lat = k_lat
        self.bearing = bearing      # > 0: the lateral gain follows the closing rate, up to k_lat
        self.inner = inner or InnerLoop()
        self.tick = 0
        self.u = None

    def reset(self, mask=None):
        self.tick = 0

    def guidance(self, task, g, n) -> np.ndarray:
        """Velocity to fly at the ring, docking-frame axes."""
        pd, st = n["pd"], task.station
        gap = -pd[:, 0]
        rho = np.hypot(pd[:, 1], pd[:, 2])
        co, gd = task.cfg["corridor"], task.cfg["guidance"]
        R = co["kos_radius"]
        v_x = task.v_des(gap, n["mass"])
        # On-axis approach: close while steering onto the axis; wait if too far off it.
        lim = np.minimum(0.02 + 0.02 * np.maximum(gap, 0.0), gd["v_far"])
        v_lat = self.lateral(task, n, gap, v_x, lim)
        tol = np.maximum(0.25, 0.1 * gap)
        v_x = np.where(rho > 2.0 * tol, np.minimum(v_x, 0.01), v_x)
        v = np.stack([v_x, v_lat[:, 0], v_lat[:, 1]], 1)
        in_corr = (gap > 0) & (rho <= task.cone_radius(gap))
        out = ~(in_corr & (gap < co["entrance"] + 20.0))
        if out.any():
            # To the entrance, around the keep-out sphere.
            E = np.einsum("nij,j->ni", st.R_b, st.port_b + np.array([co["entrance"], 0.0, 0.0]))
            rel = g["rel"]
            to = E - rel
            dist = np.linalg.norm(to, axis=1)
            d = unit(to)
            r_hat = unit(rel)
            t = np.einsum("ni,ni->n", d, r_hat)
            dn = np.linalg.norm(rel, axis=1)
            # The line of sight dips into the sphere before the entrance: slide along it, outward.
            blocked = (t < 0.0) & (dn * np.sqrt(np.maximum(1.0 - t * t, 0.0)) < 1.1 * R) & (-dn * t < dist)
            tang = unit(d - t[:, None] * r_hat)
            d_i = np.where(blocked[:, None], unit(tang + 0.3 * np.maximum((1.15 * R - dn) / R, 0.0)[:, None] * r_hat), d)
            speed = np.clip(np.sqrt(2.0 * gd["a_brake"] * dist), 0.02, gd["v_far"])
            far_v = np.einsum("nji,nj->ni", st.R_d, d_i * speed[:, None])
            v = np.where(out[:, None], far_v, v)
        return v

    def lateral(self, task, n, gap, v_x, lim) -> np.ndarray:
        """Lateral velocity of the ring (N, 2), docking-frame y and z."""
        # The gain follows the time to go: the radial offset falls as gap ** bearing, no lateral speed up front
        # that the ship must take out again, the whole gain only where the ring is close.
        k = self.k_lat if self.bearing <= 0.0 else np.minimum(self.bearing * v_x / np.maximum(gap, 0.1), self.k_lat)[:, None]
        return np.clip(-k * n.get("pf", n["pd"])[:, 1:], -lim[:, None], lim[:, None])

    def control(self, task) -> np.ndarray:
        g = task._geometry()
        n = task.nav(g)
        return self.inner.track(task, g, n, self.guidance(task, g, n))

    def command(self, task) -> Command:
        if self.tick == 0 or self.u is None:
            self.u = self.control(task)
        self.tick = (self.tick + 1) % task.decimation
        cmd = Command.zeros(task.N)
        cmd.rcs[:] = task.pwm(self.u)
        return cmd
