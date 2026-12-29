# SPDX-License-Identifier: BSD-3-Clause
"""The ship's inner loops, shared by the policy and the classical baseline: track a
velocity of the docking ring and an attitude, turning them into the six RCS channels
(the rocket's joint-level controller, in RocketSim's terms).

Translation is a velocity loop with the free relative motion fed forward (Coriolis,
centrifugal and tidal terms of the rotating port frame); the rest of the disturbances
(slosh, thruster spread, lateral CoM offset) are left to the feedback. Attitude is a
rate-limited PD loop. Dead zones keep navigation errors from firing the thrusters: a
pitch pulse moves the ship 0.005 deg/s and costs half a kilogram of nitrogen. The ones of
the translation channels follow the navigation: they widen with distance (the velocity
error grows with range, and chasing it burns a kilogram a second) and the lateral one
halves on the last metres: at the closing speed of contact 2 mm/s left uncorrected drift
over 10 cm in the last two metres, the whole radial limit.
"""
from __future__ import annotations

import numpy as np

from rocketsim.mathx import cross

ROLL_THRUSTERS = 0.25      # roll fires 2 of the catalogue's 8 thrusters: a finer, cheaper pulse
FINE_GAP = 15.0            # distance to the port where the lateral dead zone narrows [m]
DB_RANGE = 100.0           # the translation dead zones grow by their own size every so many metres


class InnerLoop:
    def __init__(self, k_v: float = 0.15, w_n: float = 0.12, zeta: float = 1.0, rate_max_deg: float = 0.3,
                 deadband=(0.02, 0.03, 0.03, 0.04, 0.04, 0.02), near: float = 1.0, cap: float = 1.0):
        self.k_v, self.w_n, self.zeta = k_v, w_n, zeta
        self.rate_max = np.radians(rate_max_deg)
        self.deadband = np.array(deadband)
        self.near = near        # a factor on every dead zone inside FINE_GAP
        self.cap = cap          # no dead zone exceeds this: a zone of 1 would refuse every demand

    def free_accel(self, task, g, n):
        """Acceleration of an unforced body in the rotating port frame, docking axes."""
        st = task.station
        Rd = st.R_d
        rho = g["rel"]
        rn2 = np.einsum("ni,ni->n", st.r, st.r)
        n2 = task.world.body.mu / rn2 ** 1.5
        rhat = st.r / np.sqrt(rn2)[:, None]
        tidal = n2[:, None] * (3.0 * np.einsum("ni,ni->n", rhat, rho)[:, None] * rhat - rho)
        centrifugal = -cross(st.w_i, cross(st.w_i, rho))
        v_i = np.einsum("nij,nj->ni", Rd, n["vd"])
        return np.einsum("nji,nj->ni", Rd, tidal + centrifugal - 2.0 * cross(st.w_i, v_i))

    def track(self, task, g, n, v_cmd: np.ndarray, e_cmd: np.ndarray | None = None) -> np.ndarray:
        """Channel demands (N, 6) in [-1, 1] for a ring velocity v_cmd (docking frame)
        and an attitude offset e_cmd from the docking attitude."""
        st = task.station
        M = n["mass"]
        I = g["inertia"]
        Fth = task.F_rcs
        a_d = self.k_v * (v_cmd - n["vd"]) - self.free_accel(task, g, n)
        a_b = np.einsum("nij,nj->ni", np.swapaxes(g["Rs"], 1, 2) @ st.R_d, a_d)
        F = M[:, None] * a_b
        # The y and z channels have 2 F_rcs in all, x has 4 F_rcs.
        u_tr = np.clip(np.stack([F[:, 1] / (2.0 * Fth), F[:, 2] / (2.0 * Fth), F[:, 0] / (4.0 * Fth)], 1), -1.0, 1.0)
        Iv = np.stack([I[:, 0, 0], I[:, 1, 1], I[:, 2, 2]], 1)
        kp, kd = self.w_n ** 2, 2.0 * self.zeta * self.w_n
        err = n["e"] if e_cmd is None else n["e"] - e_cmd
        w_goal = np.clip(-kp / kd * err, -self.rate_max, self.rate_max)
        tau = Iv * kd * (w_goal - n["wd"])
        # Torque per unit of channel, and the coupling of the translation channels: equal
        # forces at unequal arms (y: torque_z = u_y 2 F_rcs / nst sum(x); z: torque_y = -u_z ...).
        x = task.stations[None, :] - g["cm"][:, 0:1]
        T_p = 2.0 * Fth * np.abs(x).sum(1)
        T_r = ROLL_THRUSTERS * 4.0 * Fth * task.R_ship * x.shape[1]
        par = 2.0 * Fth / x.shape[1] * x.sum(1)
        u_rot = np.stack([tau[:, 0] / T_r, (tau[:, 1] + par * u_tr[:, 1]) / T_p, (tau[:, 2] - par * u_tr[:, 0]) / T_p], 1)
        u = np.clip(np.concatenate([u_rot, u_tr], 1), -1.0, 1.0)
        db = np.tile(self.deadband, (u.shape[0], 1))
        gap = -n["pd"][:, 0]
        db[:, 3:6] *= (1.0 + np.maximum(gap, 0.0) / DB_RANGE)[:, None]
        db[:, 3:5] *= np.where(gap < FINE_GAP, 0.5, 1.0)[:, None]
        if self.near != 1.0:
            db *= np.where(gap < FINE_GAP, self.near, 1.0)[:, None]
        return np.where(np.abs(u) < np.minimum(db, self.cap), 0.0, u)
