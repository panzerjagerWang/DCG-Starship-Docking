# SPDX-License-Identifier: BSD-3-Clause
"""The International Space Station as a docking target (one per environment).

The station flies on its own orbit under the world's gravity (J2) and drag, and
holds a torque-equilibrium attitude near LVLH with a slow wander, as its control
moment gyroscopes do. The target is IDA-2 on PMA-2, Harmony's forward port, whose
axis points along the station's +X (the velocity direction), so the ship comes in
from ahead of the station along the V-bar, nose first.

Sources of the numbers:
  * mass 450 t, orbit 413 x 422 km, inclination 51.64 deg (Wikipedia, ISS infobox);
  * inertia and the position of the mating plane relative to the centre of gravity:
    the IDSS-350T article of IDSS IDD Rev F, Table 3.3.1.2-1 (the standard's
    station-sized body), inertia scaled by 450/350;
  * keep-out sphere 200 m, hold points 220 m and 20 m on the port axis (NASA's
    description of Crew Dragon's approach);
  * collision capsules: truss 94 m (Wikipedia); the rest are rough sizes of this
    project, conservative where a module was left out.

Frames: LVLH has x along-track (forward), y opposite the orbit normal, z nadir; the
station body is LVLH turned by the torque-equilibrium offset and the wander. The
docking frame D has the attitude the ship must reach: x_D into the port (station
-X), y_D = station +Y, z_D = station -Z.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rocketsim.celestial.belt import segment_segment_distance
from rocketsim.mathx import cross, quat_from_matrix, quat_from_rotvec, quat_to_matrix, unit
from rocketsim.orbits import kepler

D_FROM_BODY = np.diag([-1.0, 1.0, -1.0])   # station body axes -> docking frame axes


@dataclass
class StationParams:
    mass: float = 450e3
    inertia: tuple = (1.15e8 * 450 / 350, 6.20e7 * 450 / 350, 1.65e8 * 450 / 350)
    port: tuple = (20.0, 0.0, 2.0)          # mating plane centre from the CoM, station body [m]
    perigee: float = 413e3
    apogee: float = 422e3
    inclination_deg: float = 51.64
    ballistic: float = 175.0                # m / (Cd A) [kg/m^2], the order of the station's decay
    tea_deg: float = 3.0                    # torque-equilibrium offset, each axis, uniform +-
    wander_deg: float = 0.2                 # slow attitude wander, each axis
    wander_period: tuple = (600.0, 3000.0)  # [s]


# Station capsules: end, end, radius (body axes, CoM origin). The pressurised stack
# stops short of the port: the adapters are the interface, not an obstacle.
CAPSULES = [
    ((0.0, -47.0, 0.0), (0.0, 47.0, 0.0), 2.5),      # integrated truss
    ((-40.0, 0.0, 2.0), (15.8, 0.0, 2.0), 2.2),      # pressurised stack up to Harmony
    ((14.0, -18.0, 2.0), (14.0, 12.0, 2.0), 2.2),    # Kibo and Columbus across Harmony
    ((0.0, -40.0, -36.0), (0.0, -40.0, 36.0), 7.0),  # port solar arrays
    ((0.0, 40.0, -36.0), (0.0, 40.0, 36.0), 7.0),    # starboard solar arrays
]


class Station:
    def __init__(self, world, num_envs: int, params: StationParams | None = None, air=None):
        self.world = world
        self.air = air or world.body.atmosphere
        self.N = num_envs
        self.p = params or StationParams()
        self.port_b = np.array(self.p.port)
        N = num_envs
        self.r = np.zeros((N, 3))
        self.v = np.zeros((N, 3))
        self.tea = np.zeros((N, 3))
        self.amp = np.zeros((N, 3))
        self.om = np.ones((N, 3))
        self.phase = np.zeros((N, 3))
        self.R_lv = np.tile(np.eye(3), (N, 1, 1))
        self.R_b = np.tile(np.eye(3), (N, 1, 1))
        self.R_d = np.tile(np.eye(3), (N, 1, 1))
        self.q_d = np.tile([1.0, 0.0, 0.0, 0.0], (N, 1))
        self.w_i = np.zeros((N, 3))
        self.port_r = np.zeros((N, 3))
        self.port_v = np.zeros((N, 3))
        self.rho = np.zeros(N)
        self.cap = [(np.array(a), np.array(b), r) for a, b, r in CAPSULES]

    def reset(self, mask: np.ndarray, rng: np.random.Generator, t: np.ndarray):
        n = int(mask.sum())
        if n == 0:
            return
        p, mu = self.p, self.world.body.mu
        R = self.world.body.radius
        ra, rp = R + p.apogee, R + p.perigee
        a = 0.5 * (ra + rp)
        e = (ra - rp) / (ra + rp)
        tau = 2.0 * np.pi
        r, v = kepler.elements_to_state(np.full(n, a), np.full(n, e), np.full(n, np.radians(p.inclination_deg)),
                                        rng.uniform(0, tau, n), rng.uniform(0, tau, n), rng.uniform(0, tau, n), mu)
        self.r[mask], self.v[mask] = r, v
        self.tea[mask] = np.radians(p.tea_deg) * rng.uniform(-1.0, 1.0, (n, 3))
        self.amp[mask] = np.radians(p.wander_deg) * rng.uniform(0.3, 1.0, (n, 3))
        self.om[mask] = tau / rng.uniform(*p.wander_period, (n, 3))
        self.phase[mask] = rng.uniform(0, tau, (n, 3))
        self.update_air()
        self.update_frames(t)

    def update_air(self):
        """Air density at the station (it varies on the time scale of the orbit)."""
        self.rho = self.air(np.linalg.norm(self.r, axis=1) - self.world.R)[0]

    def _accel(self, r, v):
        w = self.world
        vr = v - w.corotation(r)
        return w.body.gravity(r, w.use_j2) - (0.5 * self.rho / self.p.ballistic * np.linalg.norm(vr, axis=-1))[..., None] * vr

    def step(self, dt: float, t: np.ndarray):
        """RK4 over dt to time t (the time at the end of the step, as in sim.t)."""
        r, v = self.r, self.v
        a1 = self._accel(r, v)
        r2, v2 = r + 0.5 * dt * v, v + 0.5 * dt * a1
        a2 = self._accel(r2, v2)
        r3, v3 = r + 0.5 * dt * v2, v + 0.5 * dt * a2
        a3 = self._accel(r3, v3)
        r4, v4 = r + dt * v3, v + dt * a3
        a4 = self._accel(r4, v4)
        self.r = r + dt / 6.0 * (v + 2 * v2 + 2 * v3 + v4)
        self.v = v + dt / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
        self.update_air()
        self.update_frames(t)

    def update_frames(self, t: np.ndarray):
        r, v = self.r, self.v
        h = cross(r, v)
        y = -unit(h)
        z = -unit(r)
        x = cross(y, z)
        self.R_lv = np.stack([x, y, z], axis=-1)
        w_lv = h / np.einsum("ni,ni->n", r, r)[:, None]
        ang = self.om * t[:, None] + self.phase
        off = self.tea + self.amp * np.sin(ang)
        self.R_b = self.R_lv @ quat_to_matrix(quat_from_rotvec(off))
        self.w_i = w_lv + np.einsum("nij,nj->ni", self.R_lv, self.amp * self.om * np.cos(ang))
        self.R_d = self.R_b @ D_FROM_BODY
        self.q_d = quat_from_matrix(self.R_d)
        rp = self.R_b @ self.port_b
        self.port_r = r + rp
        self.port_v = v + cross(self.w_i, rp)

    def clearance(self, idx: np.ndarray, ends: list) -> np.ndarray:
        """Smallest clearance [m] of ship capsules (a (n,3), b (n,3), radius; inertial)
        to the station's capsules, for the environments idx."""
        out = np.full(len(idx), np.inf)
        R, r0 = self.R_b[idx], self.r[idx]
        for a0, b0, rad0 in self.cap:
            a = r0 + R @ a0
            b = r0 + R @ b0
            for a1, b1, rad1 in ends:
                out = np.minimum(out, segment_segment_distance(a, b, a1, b1) - rad0 - rad1)
        return out
