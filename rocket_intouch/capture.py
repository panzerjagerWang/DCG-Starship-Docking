# SPDX-License-Identifier: BSD-3-Clause
"""What happens at first contact: the IDSS contact envelope and soft capture.

``closing_band`` and ``contact_ratios`` are the checks at the interface plane
(IDSS IDD Rev F, Table 3.3.1.1-2). The standard's design vehicles weigh 5-25 t
(Table 3.3.1.2-1) and its note 2 lets the closing rate be adjusted to the vehicle
masses. A 200 t ship must therefore come in slower: the band here keeps the
reduced-mass kinetic energy at or below that of its heaviest design case (IDSS-25T
on IDSS-350T at 0.10 m/s) with the standard's 1:2 ratio between the two limits.

``soft_capture`` follows a batch of contacts after the latch: both bodies free,
joined by a six-axis spring-damper at the ring, for the peak interface loads
against Table 3.3.1.4-1 and the stroke. The standard prescribes loads, not the
attenuator, so stiffness, damping and stroke are this project's assumptions, sized
to stay inside the load table for the design case (25 t at 0.10 m/s).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

D2R = np.pi / 180.0

ICC_LATERAL_RATE = 0.04            # [m/s], also at the vehicle CG (note 1)
ICC_PY_RATE = 0.20 * D2R           # [rad/s], vector sum
ICC_ROLL_RATE = 0.20 * D2R
ICC_LATERAL = 0.10                 # [m]
ICC_PY = 4.0 * D2R                 # [rad], vector sum
ICC_ROLL = 4.0 * D2R
_MU_REF = 25e3 * 350e3 / (25e3 + 350e3)
E_REF = 0.5 * _MU_REF * 0.10 ** 2  # [J]

# Table 3.3.1.4-1, SCS maximum interface loads.
LIMIT_TENSION = 3900.0             # [N]
LIMIT_COMPRESSION = 6500.0         # dynamic, up to 0.1 s
LIMIT_SHEAR = 3200.0
LIMIT_BENDING = 2800.0             # [N m]

CONTACT_KEYS = ("closing", "closing_lo", "closing_hi", "lat_rate", "lat_rate_cg", "py_rate", "roll_rate",
                "lateral", "py", "roll")


def closing_band(m_ship, m_station):
    """Lower and upper closing-rate limit [m/s] for these masses."""
    mu = np.asarray(m_ship) * m_station / (np.asarray(m_ship) + m_station)
    hi = np.minimum(np.sqrt(2.0 * E_REF / mu), 0.10)
    return 0.5 * hi, hi


def contact_ratios(c: dict) -> np.ndarray:
    """Each limit's usage (n, 8); a contact is inside the envelope when all are <= 1."""
    mid = 0.5 * (c["closing_lo"] + c["closing_hi"])
    half = 0.5 * (c["closing_hi"] - c["closing_lo"])
    return np.stack([np.abs(c["closing"] - mid) / half,
                     c["lat_rate"] / ICC_LATERAL_RATE,
                     c["lat_rate_cg"] / ICC_LATERAL_RATE,
                     c["py_rate"] / ICC_PY_RATE,
                     c["roll_rate"] / ICC_ROLL_RATE,
                     c["lateral"] / ICC_LATERAL,
                     c["py"] / ICC_PY,
                     c["roll"] / ICC_ROLL], axis=-1)


@dataclass
class Attenuator:
    k_axial: float = 20e3          # [N/m]
    c_axial: float = 30e3          # [N s/m]
    k_lateral: float = 15e3
    c_lateral: float = 20e3
    k_bend: float = 20e3           # [N m/rad]
    c_bend: float = 30e3           # [N m s/rad]
    stroke_axial: float = 0.30     # [m]
    stroke_lateral: float = 0.25


def soft_capture(state: dict, att: Attenuator | None = None, duration: float = 60.0, dt: float = 0.005) -> dict:
    """Two free rigid bodies joined at the ring (small angles, docking frame, no
    orbital terms over a minute). state, arrays (n,) unless noted: m1, I1 (n,3) ship
    principal inertia, L1 CoM to ring along x; m2, I2 (3,), l2 (3,) port from the
    station's CoM in the docking frame; p (n,3) ring relative to port, v (n,3) its
    rate, e (n,3) attitude error, w (n,3) relative angular rate. The ship is in free
    drift (no post-contact thrust)."""
    a = att or Attenuator()
    n = len(state["m1"])
    m1, I1, L1 = state["m1"], state["I1"], state["L1"]
    m2, I2, l2 = state["m2"], np.asarray(state["I2"]), np.asarray(state["l2"])
    # Ship CoM and rotation are expressed relative to the rest position of the ring;
    # the station starts at rest and the whole contact state is on the ship.
    l1 = np.zeros((n, 3))
    l1[:, 0] = L1
    x1 = np.array(state["p"], float)
    v1 = np.array(state["v"], float)
    th1 = np.array(state["e"], float)
    om1 = np.array(state["w"], float)
    v1 = v1 - np.cross(om1, l1)            # the CoM's velocity from the ring's
    x2, v2 = np.zeros((n, 3)), np.zeros((n, 3))
    th2, om2 = np.zeros((n, 3)), np.zeros((n, 3))
    K = np.array([a.k_axial, a.k_lateral, a.k_lateral])
    C = np.array([a.c_axial, a.c_lateral, a.c_lateral])
    Kb = np.array([0.0, a.k_bend, a.k_bend])
    Cb = np.array([0.0, a.c_bend, a.c_bend])
    peak = dict(tension=np.zeros(n), compression=np.zeros(n), shear=np.zeros(n), bending=np.zeros(n),
                axial=np.zeros(n), lateral=np.zeros(n))
    for _ in range(int(duration / dt)):
        d = x1 + np.cross(th1, l1) - x2 - np.cross(th2, l2)
        dd = v1 + np.cross(om1, l1) - v2 - np.cross(om2, l2)
        F = -K * d - C * dd                          # on the ship at the ring, docking frame
        dth = th1 - th2
        dw = om1 - om2
        T = -Kb * dth - Cb * dw
        # Docking frame +x points into the port: F_x < 0 pushes the ship back (compression).
        peak["compression"] = np.maximum(peak["compression"], -F[:, 0])
        peak["tension"] = np.maximum(peak["tension"], F[:, 0])
        peak["shear"] = np.maximum(peak["shear"], np.hypot(F[:, 1], F[:, 2]))
        peak["bending"] = np.maximum(peak["bending"], np.hypot(T[:, 1], T[:, 2]))
        peak["axial"] = np.maximum(peak["axial"], np.abs(d[:, 0]))
        peak["lateral"] = np.maximum(peak["lateral"], np.hypot(d[:, 1], d[:, 2]))
        v1 = v1 + dt * F / m1[:, None]
        v2 = v2 - dt * F / m2
        om1 = om1 + dt * (T + np.cross(l1, F)) / I1
        om2 = om2 + dt * (-T - np.cross(l2, F)) / I2
        x1 = x1 + dt * v1
        x2 = x2 + dt * v2
        th1 = th1 + dt * om1
        th2 = th2 + dt * om2
    d = x1 + np.cross(th1, l1) - x2 - np.cross(th2, l2)
    dd = v1 + np.cross(om1, l1) - v2 - np.cross(om2, l2)
    peak["rest_speed"] = np.linalg.norm(dd, axis=1)
    peak["rest_offset"] = np.linalg.norm(d, axis=1)
    peak["loads_ok"] = (peak["compression"] <= LIMIT_COMPRESSION) & (peak["tension"] <= LIMIT_TENSION) \
        & (peak["shear"] <= LIMIT_SHEAR) & (peak["bending"] <= LIMIT_BENDING)
    peak["stroke_ok"] = (peak["axial"] <= a.stroke_axial) & (peak["lateral"] <= a.stroke_lateral)
    peak["captured"] = peak["loads_ok"] & peak["stroke_ok"] & (peak["rest_speed"] < 0.02) & (peak["rest_offset"] < 0.25)
    return peak
