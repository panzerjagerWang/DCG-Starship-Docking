# SPDX-License-Identifier: BSD-3-Clause
"""Starship docks with the International Space Station.

The ship is RocketSim's 6-DOF variable-mass vehicle (J2 gravity, gravity-gradient
torque, residual propellant slosh, thin-air drag, optional bending and torsion
modes) on an inertial orbit next to a ``Station`` on its own orbit; orbital relative
motion is not modelled, it comes out of flying both. The interface sits on the nose
tip, about 27 m ahead of the CoM, so a tenth of a degree of attitude moves it by 5 cm:
translation and rotation have to be flown together.

Actuation is the ship's nitrogen RCS, on/off thrusters behind a sigma-delta
modulator at the physics rate (the minimum pulse is one 0.1 s step, 0.9 mm/s of lateral
speed on a 200 t ship). Forward-firing thrusters, whose plume would hit the station, are
inhibited inside ``plume_inhibit`` metres (as the Shuttle's low-Z mode did): closing
speed cannot be taken back on the last stretch.

Outcomes: success is a first contact inside the IDSS envelope (see ``capture``), with
the closing rate adjusted to the masses. A contact outside it is ``bad_contact``;
inside the 200 m keep-out sphere the nose must stay in the approach corridor around
the port axis (``keep_out``).

The action (mode "setpoint") is the velocity of the ring and an attitude offset, for the
ship's inner loops (``control``): exploration then cannot tumble the ship, which on
this 27 m lever arm throws the nose out of the corridor in minutes. Mode "rcs" gives the
policy the six RCS channels directly. The observation is what the ship's relative
navigation would report, with noise and a per-episode bias.
"""
from __future__ import annotations

import pathlib

import numpy as np

from rocketsim.celestial import atmosphere as atm
from rocketsim.celestial import bodies
from rocketsim.mathx import cross, quat_conj, quat_from_rotvec, quat_mul, quat_to_matrix, quat_to_rotvec, unit
from rocketsim.sim.simulator import Command, RocketSim
from rocketsim.sim.world import World
from rocketsim.tasks.base import Box, RocketTask
from rocketsim.tasks.common import vehicle

from .baseline import DockingPilot
from .capture import CONTACT_KEYS, closing_band, contact_ratios
from .control import ROLL_THRUSTERS, InnerLoop
from .station import Station, StationParams

ROCKET = str(pathlib.Path(__file__).resolve().parents[1] / "rockets" / "starship_dock.yaml")
RCS_CHANNELS = ("roll", "pitch", "yaw", "y", "z", "x")
OBS_DIM = 47
# Memory features: lateral position through low-pass filters, through one that integrates the
# velocity solution, and lateral velocity through a low-pass filter.
MEMORY_TAUS = (10.0, 30.0, 90.0)
MEMORY_DIM = 2 * len(MEMORY_TAUS) + 2 + 2
# Training model: everything that matters at this scale without the costly parts, which
# are checked in held-out evaluation with ``fidelity: "full"``. The structural modes cost ten times the rest; jet damping and dI/dt of the nitrogen use are
# under 10 N m against 70 kN m of control; the thin air (0.03 N) acts as a ballistic drag.
FINE_REWARD = {"lateral": 0.1, "centre": 0.1}
RIGID = {"flex": False, "flex_sensing": False, "variable_mass": False, "settling": False, "ground_effect": False,
         "plume_surface": False, "unsteady_aero": False, "vortex_asymmetry": False, "vortex_shedding": False,
         "added_mass": False}
SHIP_BALLISTIC = 1450.0        # m / (Cd A) flying tail-first [kg/m^2]
NAV_TAU = 10.0                 # correlation time of the navigation filter's error [s]


def slog(x, s):
    """Signed logarithm: resolves centimetres and kilometres in one input."""
    return np.sign(x) * np.log1p(np.abs(x) / s)


class DockingSim(RocketSim):
    """RocketSim with imperfect thrusters: channel gains (thrust spread, a failed
    thruster), thrust misalignment and a lateral CoM offset the model's on-axis mass
    distribution lacks. The main engines stay off in this task, so their model is skipped."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rcs_gain = np.ones((self.N, 6))
        self.rcs_tilt = np.zeros((self.N, 3))
        self.cm_off = np.zeros((self.N, 3))

    def _thrust(self, cm, p_amb, prop):
        N, E = self.N, self.vm.engines.count
        z3 = np.zeros((N, 3))
        return z3, z3, np.zeros((N, self.vm.n_el)), np.zeros(N), np.zeros((N, E)), (0.0, 0.0)

    def _rcs(self, cm):
        c = self.cmd_rcs
        self.cmd_rcs = c * self.rcs_gain
        force, torque, mdot, el, Q = super()._rcs(cm)
        self.cmd_rcs = c
        force = force + cross(self.rcs_tilt, force)
        return force, torque - cross(self.cm_off, force), mdot, el, Q


class DockingTask(RocketTask):
    name = "docking"
    OUTCOMES = ["running", "success", "collision", "timeout", "bad_contact", "keep_out", "lost"]
    DEFAULTS = {
        "rocket": ROCKET,
        "dt": 0.1,
        "decimation": 10,
        "time_limit": [600.0, 6.0],  # seconds: base + per metre of the start distance
        "fidelity": "train",         # or "full": all of RocketSim's physics (ten times slower)
        "physics": {},               # switches on top of the fidelity's
        "station": {},
        "corridor": {"kos_radius": 200.0, "half_angle_deg": 15.0, "min_radius": 1.0, "entrance": 230.0},
        "plume_inhibit": 10.0,
        "contact_radius": 1.5,       # the ring reaches the port plane within this: it is a contact, good or bad
        "lost_range": 3000.0,
        # mode "corridor": nose in the corridor's cone, at a distance from the port;
        # mode "far": at a distance from the station, within far_cone_deg of the V-bar;
        # mode "mixed": the first up to the distance "split", the second beyond.
        "start": {"mode": "corridor", "range": [15.0, 30.0], "cone_frac": 0.6, "speed": 0.03, "attitude_deg": 3.0,
                  "rate_deg_s": 0.02, "propellant": [10000.0, 120000.0], "rcs_prop": [0.6, 1.0],
                  "far_cone_deg": 30.0, "split": 260.0},
        # 1-sigma errors of the navigation solution, correlated over NAV_TAU, on top of a
        # per-episode bias (relative to them). "scale": a factor on them, drawn per episode.
        "nav": {"p_floor": 0.02, "p_slope": 0.002, "v_floor": 0.001, "v_slope": 0.00002, "att_deg": 0.02,
                "rate_deg": 0.002, "bias": 0.5, "mass": 0.02, "scale": [1.0, 1.0]},
        "dispersions": {"thrust": 0.03, "tilt_deg": 0.3, "cm_offset": 0.1, "rcs_fail": 0.0},
        "guidance": {"a_brake": 0.003, "gate": 14.0, "v_far": 0.5},
        # The guidance's gains, the inner loop's dead-zone factor and its value near the port (0: the same),
        # and the lateral position filter: its time constant in seconds (0: none) and whether it integrates
        # the velocity solution.
        "pilot": {"k_lat": 0.06, "deadband": 1.0, "deadband_near": 0.0, "deadband_cap": 1.0, "bearing": 0.0, "filter_tau": 0.0, "filter_vel": False,
                  "law": "gain", "law_params": {}},
        "action": {"mode": "setpoint", "tau": 4.0, "rcs_power": 3.0, "narrow": True, "scale": 1.0, "memory": False},
                # lateral, centre: near-port precision terms for fine-tuning (see FINE_REWARD); from
        # scratch they would be a barrier in front of the port, and the policy learns to hover.
        "reward": {"potential": 10.0, "tube": 0.01, "lateral": 0.0, "centre": 0.0, "fuel": 0.02, "success": 100.0,
                   "quality": 50.0, "bad_contact": -50.0, "partial": 40.0, "collision": -100.0, "keep_out": -60.0,
                   "lost": -60.0, "timeout": -50.0},
    }
    PRESETS = {
        # From the 20 m hold point.
        "final": {},
        # From the 220 m hold point.
        "corridor": {"start": {"range": [150.0, 260.0], "cone_frac": 0.7, "speed": 0.1, "attitude_deg": 5.0, "rate_deg_s": 0.05}},
        # From the V-bar's neighbourhood, outside the keep-out sphere.
        "approach": {"start": {"mode": "far", "range": [300.0, 800.0], "speed": 0.1, "attitude_deg": 5.0, "rate_deg_s": 0.05}},
        # All of the above: the training distribution of one policy for the whole approach.
        "all": {"start": {"mode": "mixed", "range": [15.0, 800.0], "cone_frac": 0.7, "speed": 0.1, "attitude_deg": 5.0,
                          "rate_deg_s": 0.05}},
    }

    # ------------------------------------------------------------------ build
    def _build(self):
        c = self.cfg
        N = self.N
        self.vm = vehicle(c["rocket"])
        body = bodies.get("earth")
        self.air = body.atmosphere
        self.rho = np.full(N, 2e-12)
        extra = None
        full = c["fidelity"] == "full"
        if not full:
            body.atmosphere = atm.Vacuum()
            om = np.array([0.0, 0.0, body.rotation_rate])

            def extra(r, v, t):
                vr = v - cross(om, r)
                return -(0.5 * self.rho / SHIP_BALLISTIC * np.linalg.norm(vr, axis=-1))[..., None] * vr
        self.world = World(body, extra_accel=extra)
        self.sim = DockingSim(self.vm, self.world, N, dt=c["dt"], seed=self.seed_value, record_releases=False,
                              physics={**({} if full else RIGID), **c["physics"]})
        self.station = Station(self.world, N, StationParams(**c.get("station", {})), self.air)
        g = self.vm.aero
        self.s_ring = float(g.s_top[0])
        self.R_ship = 0.5 * float(g.D_ref[0])
        self.ship_caps = [(self.R_ship, 39.5, self.R_ship), (40.0, self.s_ring - 1.5, 1.5)]
        self.stations = self.vm.rcs_st[0]
        self.F_rcs = float(self.vm.rcs_F[0])
        co = c["corridor"]
        self.tan_cone = np.tan(np.radians(co["half_angle_deg"]))
        self.action_space = Box(-np.ones(6), np.ones(6))
        obs_dim = OBS_DIM + (MEMORY_DIM if c["action"]["memory"] else 0)
        self.observation_space = Box(-np.full(obs_dim, 20.0), np.full(obs_dim, 20.0))
        db, db_near = c["pilot"]["deadband"], c["pilot"]["deadband_near"]
        self.inner = InnerLoop(deadband=db * InnerLoop().deadband, near=db_near / db if db_near > 0.0 else 1.0, cap=c["pilot"]["deadband_cap"])
        self.pilot = DockingPilot(k_lat=c["pilot"]["k_lat"], inner=self.inner, bearing=c["pilot"]["bearing"])
        self.nav_cache: dict = {}
        self.t_limit = np.full(N, 1e9)
        self.start_d = np.zeros(N)
        self.a_prev = np.zeros((N, 6))
        self.u = np.zeros((N, 6))
        self.acc = np.zeros((N, 6))
        self.prev_gap = np.full(N, 1e9)
        self.prev_phi = np.zeros(N)
        self.rcs0 = np.zeros(N)
        self.rcs_left = np.zeros(N)
        self.bias_p = np.zeros((N, 3))
        self.bias_v = np.zeros((N, 3))
        self.bias_e = np.zeros((N, 3))
        self.nav_n = np.zeros((N, 12))
        self.nav_t = np.full(N, np.nan)
        self.nav_new = np.ones(N, dtype=bool)
        self.pf = np.zeros((N, 3))
        self.mem_p = np.zeros((N, len(MEMORY_TAUS), 3))
        self.mem_c = np.zeros((N, 3))
        self.mem_v = np.zeros((N, 3))
        self.nav_scale = np.ones(N)
        self.mass_err = np.ones(N)
        self.plume_peak = np.zeros(N)
        self.pulses = np.zeros(N)
        self.min_clear = np.full(N, 1e9)
        self.contact = {k: np.zeros(N) for k in CONTACT_KEYS}
        self.contacted = np.zeros(N, dtype=bool)
        self.icc_max = np.full(N, np.nan)
        self.capture_log: list[dict] = []
        self.sub = 0

    def set_range(self, lo: float, hi: float):
        """Curriculum: distances of the next episodes' starts."""
        self.cfg["start"]["range"] = [float(lo), float(hi)]

    # ------------------------------------------------------------------ reset
    def _reset_envs(self, mask):
        c, sim, rng, st = self.cfg, self.sim, self.rng, self.station
        n = int(mask.sum())
        if n == 0:
            return
        s = c["start"]
        sim.t[mask] = 0.0
        st.reset(mask, rng, sim.t)
        idx = np.nonzero(mask)[0]
        # Mass: residual methalox and nitrogen.
        prop = np.tile(self.vm.el_prop0, (n, 1))
        prop[:, 0] = rng.uniform(*s["propellant"], n)
        rcs = self.vm.el_rcs_cap[None] * rng.uniform(*s["rcs_prop"], (n, 1))
        _, cm, _ = self.vm.mass_properties(np.zeros(n, int), prop, rcs)
        L = np.zeros((n, 3))
        L[:, 0] = self.s_ring - cm[:, 0]
        Rd = st.R_d[idx]
        wi = st.w_i[idx] + unit(rng.normal(size=(n, 3))) * (np.radians(s["rate_deg_s"]) * rng.uniform(0, 1, n))[:, None]
        d = np.exp(rng.uniform(*np.log(s["range"]), n))
        # Attitude relative to the docking frame and speed: the dispersions a hold point at
        # this distance would really have (a curriculum starts short).
        ang = np.radians(np.minimum(s["attitude_deg"], 1.5 + 0.1 * d)) * np.sqrt(rng.uniform(0, 1, n))
        err = unit(rng.normal(size=(n, 3))) * ang[:, None]
        q = quat_mul(st.q_d[idx], quat_from_rotvec(err))
        Rs = quat_to_matrix(q)
        v_d = rng.normal(0.0, 1.0, (n, 3)) * (np.minimum(s["speed"], 0.01 + 0.003 * d) / np.sqrt(3.0))[:, None]
        psi = rng.uniform(0, 2 * np.pi, n)
        phi = np.radians(c["corridor"]["half_angle_deg"]) * s["cone_frac"] * np.sqrt(rng.uniform(0, 1, n))
        pd = np.stack([-d * np.cos(phi), d * np.sin(phi) * np.cos(psi), d * np.sin(phi) * np.sin(psi)], 1)
        ring = st.port_r[idx] + np.einsum("nij,nj->ni", Rd, pd)
        if s["mode"] != "corridor":
            far = np.full(n, True) if s["mode"] == "far" else d > s["split"]
            phi = np.radians(s["far_cone_deg"]) * np.sqrt(rng.uniform(0, 1, n))
            u_b = np.stack([np.cos(phi), np.sin(phi) * np.cos(psi), np.sin(phi) * np.sin(psi)], 1)
            ring = np.where(far[:, None], st.r[idx] + np.einsum("nij,nj->ni", st.R_b[idx], u_b) * d[:, None], ring)
        self.t_limit[mask] = c["time_limit"][0] + c["time_limit"][1] * d
        # Velocity: at rest in the rotating port frame, plus the start speed.
        rp = np.einsum("nij,nj->ni", Rs, L)
        v_ring = st.port_v[idx] + cross(st.w_i[idx], ring - st.port_r[idx]) + np.einsum("nij,nj->ni", Rd, v_d)
        r = ring - rp
        v = v_ring - cross(wi, rp)
        w = np.einsum("nji,nj->ni", Rs, wi)
        sim.reset(mask, r=r, v=v, q=q, w=w, t=0.0, prop=prop, rcs_prop=rcs)
        # Plant randomisation.
        d_ = c["dispersions"]
        gain = 1.0 + rng.normal(0.0, d_["thrust"], (n, 6))
        if d_["rcs_fail"] > 0.0:
            # One thruster of a pair lost: half the authority on one channel.
            hit = np.nonzero(rng.random(n) < d_["rcs_fail"])[0]
            gain[hit, rng.integers(0, 6, len(hit))] *= 0.5
        gain[:, 0] *= ROLL_THRUSTERS
        sim.rcs_gain[mask] = gain
        sim.rcs_tilt[mask] = rng.normal(0.0, np.radians(d_["tilt_deg"]), (n, 3))
        sim.cm_off[mask] = rng.normal(0.0, d_["cm_offset"], (n, 3)) * np.array([0.0, 1.0, 1.0])
        nv = c["nav"]
        if nv["scale"][1] > nv["scale"][0]:
            self.nav_scale[mask] = rng.uniform(*nv["scale"], n)
        else:
            self.nav_scale[mask] = nv["scale"][0]
        self.start_d[mask] = d
        self.bias_p[mask] = rng.normal(0.0, nv["bias"], (n, 3))
        self.bias_v[mask] = rng.normal(0.0, nv["bias"], (n, 3))
        self.bias_e[mask] = rng.normal(0.0, np.radians(nv["att_deg"]) * nv["bias"], (n, 3))
        self.nav_n[mask] = rng.normal(size=(n, 12))
        self.nav_new[mask] = True
        self.mass_err[mask] = 1.0 + rng.normal(0.0, nv["mass"], n)
        self.a_prev[mask] = 0.0
        self.u[mask] = 0.0
        self.acc[mask] = 0.0
        self.rcs_left[mask] = sim.rcs_prop[mask].sum(1)
        self.rcs0[mask] = self.rcs_left[mask]
        self.plume_peak[mask] = 0.0
        self.pulses[mask] = 0.0
        self.min_clear[mask] = 1e9
        self.contacted[mask] = False
        self.icc_max[mask] = np.nan
        for k in CONTACT_KEYS:
            self.contact[k][mask] = 0.0
        g = self._geometry()
        self.prev_gap[mask] = g["gap"][mask]
        self.prev_phi[mask] = self._potential(g)[mask]

    # ------------------------------------------------------------- geometry
    def _geometry(self) -> dict:
        """True relative state of the ring and the ship, docking-frame axes."""
        sim, st = self.sim, self.station
        d = sim.diag
        cm = d["cm"]
        L = np.stack([self.s_ring - cm[:, 0], -cm[:, 1], -cm[:, 2]], 1)
        Rs = quat_to_matrix(sim.q)
        rp = np.einsum("nij,nj->ni", Rs, L)
        wi = np.einsum("nij,nj->ni", Rs, sim.w)
        ring = sim.r + rp
        ring_v = sim.v + cross(wi, rp)
        if sim._fs is not None:
            # The bent nose: deflection and rate of the ring from the bending modes.
            xs = np.full((self.N, 1), self.s_ring)
            ph = sim._fs.phi(xs)[:, 0, :]
            dy = np.einsum("nm,nmp->np", ph, sim.eta)
            dv = np.einsum("nm,nmp->np", ph, sim.eta_d)
            e_b = np.zeros((self.N, 3))
            e_b[:, 1:] = dy
            ring = ring + np.einsum("nij,nj->ni", Rs, e_b)
            e_b[:, 1:] = dv
            ring_v = ring_v + np.einsum("nij,nj->ni", Rs, e_b)
        dr = ring - st.port_r
        Rd = st.R_d
        pd = np.einsum("nji,nj->ni", Rd, dr)
        vd = np.einsum("nji,nj->ni", Rd, ring_v - st.port_v - cross(st.w_i, dr))
        v_cg = np.einsum("nji,nj->ni", Rd, sim.v - st.port_v - cross(st.w_i, sim.r - st.port_r))
        e = quat_to_rotvec(quat_mul(quat_conj(st.q_d), sim.q))
        wd = sim.w - np.einsum("nji,nj->ni", Rs, st.w_i)
        rel = ring - st.r
        return {"pd": pd, "vd": vd, "e": e, "wd": wd, "v_cg": v_cg, "gap": -pd[:, 0], "rho": np.hypot(pd[:, 1], pd[:, 2]),
                "range": np.linalg.norm(pd, axis=1), "ring": ring, "Rs": Rs, "L": L, "rel": rel,
                "dist": np.linalg.norm(rel, axis=1), "mass": d["mass"], "cm": cm, "inertia": d["inertia"]}

    def cone_radius(self, gap):
        c = self.cfg["corridor"]
        return np.maximum(self.tan_cone * gap, c["min_radius"])

    def v_des(self, gap, mass):
        """Closing-speed profile: brake along a square root to the gate, then the
        middle of the contact band."""
        g = self.cfg["guidance"]
        lo, hi = closing_band(mass, self.station.p.mass)
        v = np.sqrt(2.0 * g["a_brake"] * np.maximum(gap - g["gate"], 0.0))
        return np.clip(v, 0.5 * (lo + hi), g["v_far"])

    def path_length(self, geo) -> np.ndarray:
        """Distance still to fly: straight down the corridor from inside it, else to
        the corridor's entrance around the keep-out sphere, then down it."""
        st = self.station
        c = self.cfg["corridor"]
        R = c["kos_radius"]
        inside = (geo["gap"] > 0) & (geo["dist"] < R) & (geo["rho"] <= self.cone_radius(geo["gap"]))
        out = geo["range"].copy()
        if inside.all():
            return out
        E_b = st.port_b + np.array([c["entrance"], 0.0, 0.0])
        E = np.einsum("nij,j->ni", st.R_b, E_b)
        rel = geo["rel"]
        n_p, n_e = np.maximum(geo["dist"], R * 1.0001), np.linalg.norm(E, axis=1)
        cth = np.einsum("ni,ni->n", rel, E) / (np.maximum(geo["dist"], 1e-6) * n_e)
        th = np.arccos(np.clip(cth, -1.0, 1.0))
        a_p, a_e = np.arccos(R / n_p), np.arccos(R / n_e)
        straight = np.linalg.norm(rel - E, axis=1)
        around = np.sqrt(n_p ** 2 - R ** 2) + np.sqrt(n_e ** 2 - R ** 2) + R * np.maximum(th - a_p - a_e, 0.0)
        via = np.where(th <= a_p + a_e, straight, around) + c["entrance"]
        return np.where(inside, out, via)

    def _potential(self, geo) -> np.ndarray:
        return -self.cfg["reward"]["potential"] * np.log1p(self.path_length(geo))

    # ------------------------------------------------------------- navigation
    def nav(self, geo=None) -> dict:
        """The relative navigation solution: truth plus a per-episode bias and a filter's
        slowly wandering error, growing with range (lidar and camera reading the
        station's targets). It is a function of time: every reader in a control step, a
        policy's observation or the guidance, gets the same solution."""
        g = geo or self._geometry()
        c, rng, N = self.cfg["nav"], self.rng, self.N
        dt = self.sim.dt * self.decimation
        fresh = self.sim.t != self.nav_t
        self.nav_t = self.sim.t.copy()
        a = np.exp(-dt / NAV_TAU)
        self.nav_n = np.where(fresh[:, None], a * self.nav_n + np.sqrt(1.0 - a * a) * rng.normal(size=(N, 12)), self.nav_n)
        nn = self.nav_n
        rd = g["range"][:, None]
        k = self.nav_scale[:, None]
        sp = k * np.maximum(c["p_floor"], c["p_slope"] * rd)
        sv = k * np.maximum(c["v_floor"], c["v_slope"] * rd)
        sa = k * np.radians(c["att_deg"])
        sw = k * np.radians(c["rate_deg"])
        pd = g["pd"] + sp * (self.bias_p + nn[:, 0:3])
        vd = g["vd"] + sv * (self.bias_v + nn[:, 3:6])
        e = g["e"] + k * self.bias_e + sa * nn[:, 6:9]
        w = self.sim.diag.get("imu_w", self.sim.w)
        wd = w - np.einsum("nji,nj->ni", g["Rs"], self.station.w_i) + sw * nn[:, 9:12]
        self._filter(pd, vd, fresh, dt)
        return {"pd": pd, "vd": vd, "e": e, "wd": wd, "mass": g["mass"] * self.mass_err, "pf": self.pf.copy()}

    def _filter(self, pd, vd, fresh, dt):
        """The filters behind the guidance's lateral position and a policy's memory features."""
        new = self.nav_new
        tau = self.cfg["pilot"]["filter_tau"]
        if tau > 0.0:
            drive = vd * dt if self.cfg["pilot"]["filter_vel"] else 0.0
            self.pf = np.where(fresh[:, None], self.pf + drive + dt / tau * (pd - self.pf), self.pf)
            self.pf[new] = pd[new]
        else:
            self.pf = pd
        if self.cfg["action"]["memory"]:
            for i, t in enumerate(MEMORY_TAUS):
                self.mem_p[:, i] = np.where(fresh[:, None], self.mem_p[:, i] + dt / t * (pd - self.mem_p[:, i]), self.mem_p[:, i])
            self.mem_c = np.where(fresh[:, None], self.mem_c + vd * dt + dt / MEMORY_TAUS[1] * (pd - self.mem_c), self.mem_c)
            self.mem_v = np.where(fresh[:, None], self.mem_v + dt / MEMORY_TAUS[1] * (vd - self.mem_v), self.mem_v)
            self.mem_p[new] = pd[new][:, None]
            self.mem_c[new] = pd[new]
            self.mem_v[new] = vd[new]
        self.nav_new = np.zeros(self.N, dtype=bool)

    def authority(self, geo):
        """Translational and angular acceleration at full thrust, from the known
        mass properties (without the unknown thruster spread)."""
        cmx = geo["cm"][:, 0]
        arm = np.abs(self.stations[None, :] - cmx[:, None]).sum(1)
        M = geo["mass"]
        I = geo["inertia"]
        return (2.0 * self.F_rcs / M, 4.0 * self.F_rcs / M, 2.0 * self.F_rcs * arm / I[:, 1, 1],
                ROLL_THRUSTERS * 4.0 * self.F_rcs * self.R_ship * len(self.stations) / I[:, 0, 0])

    def _observe(self):
        g = self._geometry()
        n = self.nav(g)
        self.nav_cache = n
        pd, vd, e, wd = n["pd"], n["vd"], n["e"], n["wd"]
        st = self.station
        gap = -pd[:, 0]
        rho = np.hypot(pd[:, 1], pd[:, 2])
        M = n["mass"]
        lo, hi = closing_band(M, st.p.mass)
        vdes = self.v_des(gap, M)
        rel_lv = np.einsum("nji,nj->ni", st.R_lv, g["rel"])
        vcg_lv = np.einsum("nji,nj->ni", st.R_lv, self.sim.v - st.v - cross(st.w_i, self.sim.r - st.r))
        c = self.cfg["corridor"]
        a_y, _, al_p, _ = self.authority(g)
        scal = np.stack([np.tanh((g["dist"] - c["kos_radius"]) / 50.0),
                         np.tanh((self.cone_radius(gap) - rho) / np.maximum(self.cone_radius(gap), 1.0)),
                         slog(vd[:, 0] - vdes, 0.005),
                         hi / 0.05,
                         (gap < self.cfg["plume_inhibit"]).astype(float)], 1)
        # The nitrogen left in absolute terms: a ship that started short must know to fly slower.
        auth = np.stack([M / 2e5, a_y / 0.01, al_p / 1e-3, g["L"][:, 0] / 30.0,
                         self.sim.rcs_prop.sum(1) / self.vm.el_rcs_cap.sum()], 1)
        obs = np.concatenate([pd / 100.0, slog(pd, 0.1), vd, slog(vd, 0.005), e / np.pi, slog(e, 0.005),
                              wd / 0.02, slog(wd, 5e-4), slog(rel_lv, 10.0), slog(vcg_lv, 0.05), scal, auth,
                              self.a_prev, (self.sim.t / self.t_limit)[:, None]], 1)
        if self.cfg["action"]["memory"]:
            obs = np.concatenate([obs, slog(self.mem_p[:, :, 1:].reshape(self.N, -1), 0.02), slog(self.mem_c[:, 1:], 0.02),
                                  slog(self.mem_v[:, 1:], 0.002)], 1)
        return np.clip(obs, -20.0, 20.0)

    # ------------------------------------------------------------------ act
    def map_action(self, a: np.ndarray) -> np.ndarray:
        """Action -> channel demands. The signed power keeps fine control near zero with
        the full range available."""
        c = self.cfg["action"]
        if c["mode"] == "rcs":
            self.a_prev = a
            return np.sign(a) * np.abs(a) ** c["rcs_power"]
        # A low-pass on the demand: inside the plume zone the ship can only speed up, so
        # white exploration noise would bias the closing speed up (rectified by the thrusters).
        k = 1.0 - np.exp(-self.sim.dt * self.decimation / c["tau"])
        self.a_prev = self.a_prev + k * (a - self.a_prev)
        g = self._geometry()
        v_cmd, e_cmd = self.setpoints(self.a_prev)
        if c["mode"] == "residual":
            # The action corrects the classical guidance: a zero action flies the baseline.
            v_cmd = v_cmd + self.pilot.guidance(self, g, self.nav_cache)
        return self.inner.track(self, g, self.nav_cache, v_cmd, e_cmd)

    def setpoints(self, sp: np.ndarray):
        """Action -> ring velocity (docking frame) and attitude offset, on ranges that
        narrow toward the port: at contact the closing band spans about a sixth of the range."""
        gap = np.maximum(-self.nav_cache["pd"][:, 0], 0.0)
        if not self.cfg["action"]["narrow"]:
            gap = np.full_like(gap, 1e6)     # the ranges of the far field all the way in
        scale = self.cfg["action"]["scale"]
        vx = np.clip(0.06 + 0.01 * gap, 0.06, max(1.2 * self.cfg["guidance"]["v_far"] * scale, 0.06))
        vl = np.clip(0.01 + 0.01 * gap, 0.01, max(0.5 * scale, 0.01))
        # On the 27 m lever arm 0.1 deg moves the ring by 5 cm, half of the radial limit.
        att = np.radians(np.clip(0.1 + 0.1 * gap, 0.1, max(5.0 * scale, 0.1)))
        v_cmd = np.stack([vx * sp[:, 0], vl * sp[:, 1], vl * sp[:, 2]], 1)
        e_cmd = np.stack([np.radians(2.0) * sp[:, 3], att * sp[:, 4], att * sp[:, 5]], 1)
        return v_cmd, e_cmd

    def pwm(self, u: np.ndarray) -> np.ndarray:
        """Throttle-like channel demands -> on/off thruster firing for one physics step."""
        u = u.copy()
        near = self.prev_gap < self.cfg["plume_inhibit"]
        u[near, 5] = np.maximum(u[near, 5], 0.0)
        # A channel with no demand forgets its remainder: no stray pulse long after.
        self.acc = np.where(u == 0.0, 0.9 * self.acc, self.acc + u)
        out = np.clip(np.round(self.acc), -1.0, 1.0)
        self.acc -= out
        self.pulses += np.abs(out).sum(1)
        # Plume pressure at the port: forward-firing thrusters of the forward station.
        brake = np.where(out[:, 5] < 0.0, 2.0 * self.F_rcs, 0.0)
        dp = np.maximum(self.prev_gap + self.s_ring - self.stations[0], 1.0)
        self.plume_peak = np.maximum(self.plume_peak, brake * 3.0 / (2.0 * np.pi * dp * dp))
        return out

    def _decode(self, action) -> Command:
        cmd = Command.zeros(self.N)
        cmd.rcs[:] = self.pwm(self.u)
        return cmd

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).reshape(self.N, -1), -1.0, 1.0)
        self.u = self.map_action(a)
        return self._advance(lambda: self._decode(a))

    # ------------------------------------------------------------- evaluate
    def _advance(self, make_cmd):
        self.sub = 0
        return super()._advance(make_cmd)

    def _evaluate(self):
        """The station follows every physics step; the rest of the bookkeeping runs at
        the control rate (the ring moves centimetres per control step near the port)."""
        c, sim, st = self.cfg, self.sim, self.station
        N = self.N
        st.step(sim.dt, sim.t)
        self.sub += 1
        if self.sub < self.decimation:
            return np.zeros(N), np.zeros(N, dtype=bool), np.zeros(N, dtype=bool), np.zeros(N, dtype=int)
        self.rho = st.rho
        rw = c["reward"]
        dt = sim.dt * self.decimation
        g = self._geometry()
        gap, rho, rng_, vd, e, wd = g["gap"], g["rho"], g["range"], g["vd"], g["e"], g["wd"]
        M = g["mass"]
        lo, hi = closing_band(M, st.p.mass)
        # Potential shaping plus a tube around the nominal approach that narrows to
        # the contact tolerances at the port.
        phi = self._potential(g)
        r = phi - self.prev_phi
        self.prev_phi = phi
        vdes = self.v_des(gap, M)
        lat_s = 0.05 + 0.05 * rng_
        vc_s = 0.008 + 0.01 * rng_
        vl_s = 0.015 + 0.01 * rng_
        a_s = np.radians(np.minimum(1.0 + 0.05 * rng_, 10.0))
        w_s = np.radians(np.minimum(0.05 + 0.01 * rng_, 0.5))
        vl = np.hypot(vd[:, 1], vd[:, 2])
        tube = (np.minimum((rho / lat_s) ** 2, 4.0) + np.minimum(((vd[:, 0] - vdes) / vc_s) ** 2, 4.0)
                + np.minimum((vl / vl_s) ** 2, 4.0) + np.minimum(((np.linalg.norm(e, axis=1)) / a_s) ** 2, 4.0)
                + np.minimum((np.linalg.norm(wd, axis=1) / w_s) ** 2, 4.0))
        r = r - rw["tube"] * tube * dt
        # Close in, every centimetre of radial offset and every mm/s off the band's centre counts:
        # the tube's terms saturate, the contact reward sees each limit as one of eight, and
        # the discount alone lets the closing speed creep up to the band's edge.
        close = np.exp(-rng_ / 10.0) * dt
        r = r - rw["lateral"] * close * np.log1p((rho / 0.02) ** 2)
        r = r - rw["centre"] * close * np.log1p(((vd[:, 0] - 0.5 * (lo + hi)) / (0.15 * (hi - lo))) ** 2)
        left = sim.rcs_prop.sum(1)
        r = r - rw["fuel"] * (self.rcs_left - left)
        self.rcs_left = left
        term = np.zeros(N, dtype=bool)
        trunc = sim.t >= self.t_limit
        code = np.zeros(N, dtype=int)
        # Clearance to the station's structure (only worth computing nearby).
        near = np.nonzero(g["dist"] < 120.0)[0]
        if near.size:
            Rs = g["Rs"][near]
            base = sim.r[near]
            cmx = g["cm"][near, 0]
            caps = []
            for s0, s1, rad in self.ship_caps:
                a = np.zeros((near.size, 3))
                b = np.zeros((near.size, 3))
                a[:, 0], b[:, 0] = s0 - cmx, s1 - cmx
                caps.append((base + np.einsum("nij,nj->ni", Rs, a), base + np.einsum("nij,nj->ni", Rs, b), rad))
            clear = st.clearance(near, caps)
            self.min_clear[near] = np.minimum(self.min_clear[near], clear)
            hit = np.zeros(N, dtype=bool)
            hit[near] = clear < 0.0
            term |= hit
            code = np.where(hit, 2, code)
            r = np.where(hit, r + rw["collision"], r)
        # Keep-out sphere and approach corridor.
        kos = (g["dist"] < c["corridor"]["kos_radius"]) & (rho > self.cone_radius(np.maximum(gap, 0.0)))
        kos &= ~term
        term |= kos
        code = np.where(kos, 5, code)
        r = np.where(kos, r + rw["keep_out"], r)
        # Interface plane: first contact.
        cross_ = (gap <= 0.0) & (self.prev_gap > 0.0) & (rho <= c["contact_radius"]) & ~term
        self.prev_gap = gap
        if cross_.any():
            idx = np.nonzero(cross_)[0]
            ct = {"closing": vd[idx, 0], "closing_lo": lo[idx], "closing_hi": hi[idx],
                  "lat_rate": vl[idx], "lat_rate_cg": np.hypot(g["v_cg"][idx, 1], g["v_cg"][idx, 2]),
                  "py_rate": np.hypot(wd[idx, 1], wd[idx, 2]), "roll_rate": np.abs(wd[idx, 0]),
                  "lateral": rho[idx], "py": np.hypot(e[idx, 1], e[idx, 2]), "roll": np.abs(e[idx, 0])}
            ratio = contact_ratios(ct)
            worst = ratio.max(1)
            good = worst <= 1.0
            for k in CONTACT_KEYS:
                self.contact[k][idx] = ct[k]
            self.contacted[idx] = True
            self.icc_max[idx] = worst
            r[idx] += np.where(good, rw["success"] + rw["quality"] * np.clip(1.0 - ratio.mean(1), 0.0, 1.0),
                               rw["bad_contact"] + rw["partial"] * (ratio <= 1.0).mean(1))
            term[idx] = True
            code[idx] = np.where(good, 1, 4)
            I_d = np.diagonal(g["inertia"][idx], axis1=1, axis2=2)
            self.capture_log.append({"m1": M[idx].copy(), "I1": I_d.copy(), "L1": g["L"][idx, 0].copy(),
                                     "p": g["pd"][idx].copy(), "v": vd[idx].copy(), "e": e[idx].copy(),
                                     "w": wd[idx].copy(), "good": good.copy()})
        lost = (rng_ > c["lost_range"]) & ~term
        term |= lost
        code = np.where(lost, 6, code)
        r = np.where(lost, r + rw["lost"], r)
        tout = trunc & ~term
        code = np.where(tout, 3, code)
        r = np.where(tout, r + rw["timeout"], r)
        return r, term, trunc, code

    def _episode_extra(self, mask):
        out = {"time": self.sim.t[mask].copy(), "fuel_kg": (self.rcs0 - self.sim.rcs_prop.sum(1))[mask],
               "mass": self.sim.diag["mass"][mask].copy(), "final_range": np.linalg.norm(self._geometry()["pd"], axis=1)[mask],
               "plume_pa": self.plume_peak[mask].copy(), "pulses": self.pulses[mask].copy(),
               "min_clear": self.min_clear[mask].copy(), "icc_worst": self.icc_max[mask].copy(),
               "contact": self.contacted[mask].astype(float), "env": np.nonzero(mask)[0], "start_d": self.start_d[mask].copy(),
               "rcs0": self.rcs0[mask].copy(), "rcs_end": self.sim.rcs_prop.sum(1)[mask]}
        for k in CONTACT_KEYS:
            out["c_" + k] = self.contact[k][mask].copy()
        return out

    def baseline(self):
        law = self.cfg["pilot"]["law"]
        if law != "gain":
            # The comparison laws of the paper: another lateral law on the same closing profile and inner loops.
            from .comparators import make_pilot
            return make_pilot(law, self.cfg["pilot"]["law_params"], self)
        return DockingPilot(k_lat=self.pilot.k_lat, inner=self.inner, bearing=self.pilot.bearing)
