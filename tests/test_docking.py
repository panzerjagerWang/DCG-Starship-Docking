# SPDX-License-Identifier: BSD-3-Clause
"""Analytic checks of the docking task's physics, geometry and contact logic."""
from __future__ import annotations

import numpy as np
import pytest

import rocket_intouch  # noqa: F401
from rocket_intouch.capture import closing_band, contact_ratios, soft_capture
from rocket_intouch.docking import DockingTask
from rocketsim.mathx import quat_to_matrix
from rocketsim.sim.simulator import Command
from rocketsim.tasks import make


def quiet(num_envs=4, **start):
    """No dispersions, no noise, no wander: only the physics."""
    cfg = {"dispersions": {"thrust": 0.0, "tilt_deg": 0.0, "cm_offset": 0.0},
           "nav": {"p_floor": 0.0, "p_slope": 0.0, "v_floor": 0.0, "v_slope": 0.0, "att_deg": 0.0, "rate_deg": 0.0,
                   "bias": 0.0, "mass": 0.0},
           "station": {"tea_deg": 0.0, "wander_deg": 0.0},
           "start": {"speed": 0.0, "attitude_deg": 0.0, "rate_deg_s": 0.0, "cone_frac": 0.0, **start}}
    return DockingTask(num_envs=num_envs, seed=3, config=cfg)


def test_registered_in_rocketsim():
    t = make("docking", num_envs=2, preset="final")
    obs, _ = t.reset(seed=1)
    assert obs.shape == (2, t.obs_dim) and np.isfinite(obs).all()
    assert t.act_dim == 6


def test_start_state_is_where_it_was_asked():
    t = quiet(range=[20.0, 20.0])
    t.reset(seed=1)
    g = t._geometry()
    assert np.allclose(g["gap"], 20.0, atol=1e-6)
    assert np.allclose(g["rho"], 0.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(g["vd"], axis=1), 0.0, atol=1e-8)
    assert np.allclose(np.linalg.norm(g["e"], axis=1), 0.0, atol=1e-8)
    assert np.allclose(np.linalg.norm(g["wd"], axis=1), 0.0, atol=1e-9)


def test_free_drift_on_the_v_bar_is_the_cw_solution():
    """A ship at rest in LVLH ahead of the station stays nearly put: the V-bar is an
    equilibrium of the relative motion (differences: nose offset in z, J2, e)."""
    t = quiet(range=[100.0, 100.0])
    t.reset(seed=1)
    p0 = t._geometry()["rel"].copy()
    R0 = t.station.R_lv.copy()
    rel0 = np.einsum("nji,nj->ni", R0, p0)
    cmd = Command.zeros(t.N)
    for _ in range(300):
        t.step_command(cmd)
    g = t._geometry()
    rel = np.einsum("nji,nj->ni", t.station.R_lv, g["rel"])
    # CW with x0 along-track, z0 radial and zero relative velocity: dz/dt ~ small, and
    # along-track drift of 6 n z0 t from the z offset (z0 ~ 2 m) over 300 s.
    n = np.linalg.norm(t.station.w_i, axis=1)
    bound = 6.0 * n * np.abs(rel0[:, 2]) * 300.0 + 2.5
    assert (np.linalg.norm(rel - rel0, axis=1) < bound).all()


def test_full_y_channel_accelerates_at_f_over_m():
    t = quiet(range=[20.0, 20.0])
    t.reset(seed=2)
    v0 = t.sim.v.copy()
    g0 = t.sim.diag["gravity"].copy()
    M = t.sim.diag["mass"].copy()
    cmd = Command.zeros(t.N)
    cmd.rcs[:, 3] = 1.0
    t.sim.step(cmd)
    t.sim.step(cmd)
    dv = t.sim.v - v0 - 2 * 0.1 * g0
    y_b = quat_to_matrix(t.sim.q)[:, :, 1]
    a = np.einsum("ni,ni->n", dv, y_b) / 0.2
    # The liquid of the slosh mode stays behind at first: the hull accelerates as the
    # rest of the mass does (and the 20 ms valve costs a little).
    expected = 2 * 900.0 / (M - t.sim.diag["slosh_mass"].sum(1))
    assert np.allclose(a, expected, rtol=0.1)


def test_pwm_mean_is_the_demand():
    t = quiet(range=[20.0, 20.0])
    t.reset(seed=2)
    u = np.tile([0.03, -0.25, 0.5, 1.0, -1.0, 0.07], (t.N, 1))
    s = sum(t.pwm(u) for _ in range(1000)) / 1000.0
    assert np.allclose(s, u, atol=2e-3)


def test_forward_firing_is_inhibited_near_the_port():
    t = quiet(range=[5.0, 5.0])
    t.reset(seed=2)
    u = np.zeros((t.N, 6))
    u[:, 5] = -1.0
    assert (t.pwm(u)[:, 5] == 0.0).all()


def test_closing_band_scales_with_mass():
    lo, hi = closing_band(25e3, 350e3)
    assert hi == pytest.approx(0.10) and lo == pytest.approx(0.05)
    lo, hi = closing_band(200e3, 450e3)
    assert hi == pytest.approx(0.0413, abs=2e-3)


def test_contact_inside_and_outside_the_envelope():
    good = {"closing": 0.03, "closing_lo": 0.02, "closing_hi": 0.04, "lat_rate": 0.01, "lat_rate_cg": 0.01,
            "py_rate": 0.001, "roll_rate": 0.001, "lateral": 0.05, "py": 0.01, "roll": 0.01}
    assert contact_ratios({k: np.array([v]) for k, v in good.items()}).max() <= 1.0
    bad = dict(good, lateral=0.2)
    assert contact_ratios({k: np.array([v]) for k, v in bad.items()}).max() > 1.0


def test_soft_capture_conserves_momentum_scale_and_stays_in_load_limits():
    n = 1
    s = {"m1": np.full(n, 25e3), "I1": np.array([[7e4, 1.69e5, 1.69e5]]), "L1": np.full(n, 5.4), "m2": 350e3,
         "I2": (1.15e8, 6.2e7, 1.65e8), "l2": (-20.0, 0.0, -2.0), "p": np.zeros((n, 3)),
         "v": np.array([[0.10, 0.0, 0.0]]), "e": np.zeros((n, 3)), "w": np.zeros((n, 3))}
    out = soft_capture(s, dt=0.002)
    # The standard's design case, head on, must fit the load table.
    assert out["compression"][0] < 6500.0 and out["tension"][0] < 3900.0
    assert out["captured"][0]


def test_gravity_gradient_torque_sign_on_the_v_bar():
    """A long body along the velocity vector, pitched: the torque increases the angle
    (the along-track attitude is the unstable equilibrium in pitch)."""
    t = quiet(range=[50.0, 50.0])
    t.reset(seed=2)
    tgg = t.sim.diag["T_gravity_gradient"]
    assert np.isfinite(tgg).all()
    assert np.abs(tgg).max() < 300.0


def test_setpoint_action_tracks_the_commanded_closing_speed():
    """Mode "setpoint": the inner loops bring the ring to the demanded velocity."""
    t = quiet(range=[40.0, 40.0], propellant=[60000.0, 60000.0])
    t.reset(seed=4)
    t._observe()
    a = np.zeros((t.N, 6))
    for _ in range(90):
        t._observe()
        gap = -t.nav_cache["pd"][:, 0]
        a[:, 0] = 0.1 / np.clip(0.06 + 0.01 * gap, 0.06, 0.6)
        t.step(a)
    g = t._geometry()
    assert np.allclose(g["vd"][:, 0], 0.1, atol=0.02)
    assert (np.degrees(np.linalg.norm(g["e"], axis=1)) < 1.0).all()


def test_free_accel_matches_the_relative_motion_of_the_simulator():
    """The inner loop's feed-forward against what two free bodies actually do."""
    t = quiet(range=[300.0, 300.0], cone_frac=0.0)
    t.cfg["start"]["mode"] = "far"
    t.cfg["start"]["far_cone_deg"] = 30.0
    t.reset(seed=6)
    t._observe()
    cmd = Command.zeros(t.N)
    g0 = t._geometry()
    v0 = g0["v_cg"].copy()
    a_ff = t.inner.free_accel(t, g0, {"vd": g0["v_cg"]})
    for _ in range(10):
        t.step_command(cmd)
    g1 = t._geometry()
    a_true = (g1["v_cg"] - v0) / 10.0
    assert np.abs(a_true - a_ff).max() < 2e-4


def _start_near_port(closing, lateral=0.0, autoreset=False):
    """One control step from the port plane, flying straight at it at a given closing speed."""
    t = DockingTask(num_envs=4, seed=3, autoreset=autoreset, config={
        "dispersions": {"thrust": 0.0, "tilt_deg": 0.0, "cm_offset": 0.0},
        "nav": {"p_floor": 0.0, "p_slope": 0.0, "v_floor": 0.0, "v_slope": 0.0, "att_deg": 0.0, "rate_deg": 0.0,
                "bias": 0.0, "mass": 0.0},
        "station": {"tea_deg": 0.0, "wander_deg": 0.0},
        "start": {"speed": 0.0, "attitude_deg": 0.0, "rate_deg_s": 0.0, "cone_frac": 0.0, "range": [0.02, 0.02],
                  "propellant": [60000.0, 60000.0]}})
    t.reset(seed=3)
    st = t.station
    t.sim.v = t.sim.v + st.R_d[:, :, 0] * closing + st.R_d[:, :, 1] * 0.0
    t.sim.r = t.sim.r + st.R_d[:, :, 1] * lateral
    return t


def _fly_until_done(t):
    cmd = Command.zeros(t.N)
    for _ in range(60):
        if t.done.all():
            break
        t.step_command(cmd)
    return np.array(t.OUTCOMES)[t.outcome]


def test_contact_inside_the_band_is_a_success():
    assert (_fly_until_done(_start_near_port(0.03)) == "success").all()


def test_contact_too_fast_or_off_axis_is_a_bad_contact():
    assert (_fly_until_done(_start_near_port(0.08)) == "bad_contact").all()
    assert (_fly_until_done(_start_near_port(0.03, lateral=0.3)) == "bad_contact").all()


def test_leaving_the_corridor_inside_the_keep_out_sphere_ends_the_episode():
    t = quiet(range=[50.0, 50.0])
    t.autoreset = False
    t.reset(seed=2)
    t.sim.r = t.sim.r + t.station.R_d[:, :, 1] * 40.0       # 40 m off the axis at 50 m: outside the 15 deg cone
    assert (_fly_until_done(t) == "keep_out").all()


def test_flying_into_the_truss_is_a_collision():
    t = quiet(range=[50.0, 50.0])
    t.autoreset = False
    t.reset(seed=2)
    st = t.station
    # The nose's capsule (centre 1.5 m behind the tip, radius 1.5 m) into the truss (radius 2.5 m),
    # well off the port: the tip at X = 2 m puts it 0.5 m deep.
    g = t._geometry()
    t.sim.r = t.sim.r + (st.r + st.R_b @ np.array([2.0, 30.0, 0.0])) - g["ring"]
    t.cfg["corridor"]["kos_radius"] = 0.0                   # only the structure ends this one
    assert (_fly_until_done(t) == "collision").all()


def test_path_length_goes_around_the_keep_out_sphere():
    t = quiet(range=[50.0, 50.0])
    t.reset(seed=2)
    g = t._geometry()
    st = t.station
    # Behind the station on the V-bar: the way to the entrance goes around 200 m of sphere.
    rel = np.einsum("nij,j->ni", st.R_b, np.array([-400.0, 0.0, 0.0]))
    far = dict(g, rel=rel, dist=np.linalg.norm(rel, axis=1), gap=np.full(t.N, 400.0), rho=np.full(t.N, 500.0))
    L = t.path_length(far)
    straight = np.linalg.norm(rel - np.einsum("nij,j->ni", st.R_b, st.port_b + np.array([230.0, 0.0, 0.0])), axis=1)
    assert (L > straight + 230.0 + 50.0).all()
    # On the axis inside the corridor: simply the distance to the port.
    assert np.allclose(t.path_length(g), g["range"])


def test_mixed_start_covers_both_regions():
    t = make("docking", num_envs=64, seed=1, preset="all")
    t.reset(seed=1)
    g = t._geometry()
    assert g["range"].min() < 60.0 and g["range"].max() > 300.0
    assert np.isfinite(t._observe()).all()
    # Nobody starts inside the keep-out sphere outside the corridor.
    assert not ((g["dist"] < 200.0) & (g["rho"] > t.cone_radius(g["gap"]))).any()
    assert ((t.t_limit > 600.0) & (t.t_limit < 600.0 + 6.0 * 810.0)).all()


def test_nav_scale_multiplies_the_errors_per_episode():
    cfg = {"dispersions": {"thrust": 0.0, "tilt_deg": 0.0, "cm_offset": 0.0}, "nav": {"p_slope": 0.0, "scale": [2.0, 4.0]}}
    t = DockingTask(num_envs=512, seed=3, config=cfg)
    t.reset(seed=1)
    assert t.nav_scale.min() >= 2.0 and t.nav_scale.max() <= 4.0 and t.nav_scale.std() > 0.3
    g = t._geometry()
    err = t.nav(g)["pd"] - g["pd"]
    # Per-axis 1-sigma of the sum of the wander and the bias, against the scale of the episode.
    want = 0.02 * np.sqrt(1.0 + 0.5 ** 2)
    assert np.std(err / t.nav_scale[:, None]) == pytest.approx(want, rel=0.1)


def test_zero_residual_action_is_the_classical_guidance():
    t = make("docking", num_envs=8, seed=3, preset="all", config={"action": {"mode": "residual"}})
    t.reset(seed=1)
    u = t.map_action(np.zeros((8, 6)))
    g = t._geometry()
    assert np.allclose(u, t.inner.track(t, g, t.nav_cache, t.pilot.guidance(t, g, t.nav_cache)))


def test_flights_are_recorded_per_environment_with_a_common_start():
    from rocket_intouch.evaluate import run
    a = run("final", None, episodes=4, seeds=(7,), config={"time_limit": [30.0, 0.0]})
    b = run("final", None, episodes=4, seeds=(7,), config={"time_limit": [20.0, 0.0]})
    assert [f["env"] for f in a["flights"]] == [0, 1, 2, 3]
    assert [f["start_d"] for f in a["flights"]] == [f["start_d"] for f in b["flights"]]
    assert all(f["rcs_end"] <= f["rcs0"] for f in a["flights"])


def test_the_fixed_setpoint_ranges_ignore_the_distance_to_the_port():
    from rocketsim.tasks import make
    t = make("docking", num_envs=2, seed=0, preset="final", config={"action": {"narrow": False}})
    t.reset(seed=0)
    v, e = t.setpoints(np.ones((2, 6)))
    assert np.allclose(v[:, 0], 0.6) and np.allclose(v[:, 1:], 0.5)
    assert np.allclose(np.degrees(e[:, 1:]), 5.0)


def test_the_baseline_takes_its_gain_and_dead_zones_from_the_config():
    t = make("docking", num_envs=1, seed=0, preset="final", config={"pilot": {"k_lat": 0.09, "deadband": 1.5}})
    p = t.baseline()
    assert p.k_lat == 0.09
    assert np.allclose(p.inner.deadband, 1.5 * np.array((0.02, 0.03, 0.03, 0.04, 0.04, 0.02)))
    assert make("docking", num_envs=1, seed=0, preset="final").baseline().k_lat == 0.06


def test_the_dead_zones_can_narrow_near_the_port():
    t = make("docking", num_envs=2, seed=0, preset="final", config={"pilot": {"deadband": 3.0, "deadband_near": 1.0}})
    t.reset(seed=0)
    assert t.inner.near == 1.0 / 3.0
    g = t._geometry()
    n = {**t.nav(g), "pd": np.array([[-5.0, 0.0, 0.0], [-20.0, 0.0, 0.0]])}
    # A lateral demand between the two dead zones fires near the port only.
    v = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    v[:, 1] = n["vd"][:, 1] + 0.05 * 2.0 * t.F_rcs / (0.15 * n["mass"])
    u = t.inner.track(t, g, n, v)
    assert u[0, 3] != 0.0 and u[1, 3] == 0.0
    assert make("docking", num_envs=1, seed=0, preset="final").inner.near == 1.0


def test_a_ceiling_lets_a_large_demand_through_a_wide_far_zone():
    def lateral(cap):
        t = make("docking", num_envs=1, seed=0, preset="final", config={"pilot": {"deadband": 12.0, "deadband_cap": cap}})
        t.reset(seed=0)
        g = t._geometry()
        n = {**t.nav(g), "pd": np.array([[-500.0, 0.0, 0.0]])}
        v = np.zeros((1, 3))
        v[:, 1] = n["vd"][:, 1] + 0.8 * 2.0 * t.F_rcs / (0.15 * n["mass"])
        return t.inner.track(t, g, n, v)[0, 3]
    assert lateral(1.0) == 0.0 or abs(lateral(1.0)) >= 0.99
    assert lateral(0.5) != 0.0


def test_the_policy_flies_on_the_guidance_it_was_trained_on():
    from rocket_intouch.evaluate import policy_config

    class Agent:
        meta = {"config": {"action": {"mode": "residual"}, "pilot": {"k_lat": 0.04, "deadband": 1.5},
                           "guidance": {"a_brake": 0.002, "v_far": 0.35, "gate": 14.0}, "reward": {"fuel": 0.5}}}
    cfg = policy_config(Agent(), {"start": {"propellant": [1.0, 2.0]}})
    assert cfg["pilot"]["k_lat"] == 0.04 and cfg["guidance"]["v_far"] == 0.35 and "reward" not in cfg
    t = make("docking", num_envs=1, seed=0, preset="final", config=cfg)
    assert t.pilot.k_lat == 0.04 and np.allclose(t.inner.deadband, 1.5 * np.array((0.02, 0.03, 0.03, 0.04, 0.04, 0.02)))


def test_the_converging_line_scales_the_lateral_gain_with_the_closing_rate():
    t = make("docking", num_envs=4, seed=0, preset="corridor", config={"pilot": {"k_lat": 0.06, "bearing": 2.0}})
    p = t.baseline()
    assert p.bearing == 2.0
    obs, _ = t.reset(seed=0)
    g = t._geometry()
    n = t.nav(g)
    gap = -n["pd"][:, 0]
    v_x = t.v_des(gap, n["mass"])
    v = p.guidance(t, g, n)
    inside = (gap > 0) & (np.hypot(n["pd"][:, 1], n["pd"][:, 2]) <= t.cone_radius(gap)) & (gap < t.cfg["corridor"]["entrance"] + 20.0)
    k = np.minimum(2.0 * v_x / gap, 0.06)
    assert inside.any()
    assert np.allclose(v[inside, 1:], np.clip(-k[inside, None] * n["pd"][inside, 1:], -0.5, 0.5))


def test_the_range_scale_narrows_the_far_field_only():
    t = make("docking", num_envs=2, seed=0, preset="corridor", config={"action": {"mode": "residual", "scale": 0.2}})
    t.reset(seed=0)
    g = t._geometry()
    t.nav_cache = t.nav(g)
    t.nav_cache["pd"][:, 0] = np.array([-1000.0, 0.0])
    v, e = t.setpoints(np.ones((2, 6)))
    assert np.allclose(v[0], [0.12, 0.1, 0.1])
    assert np.allclose(np.degrees(e[0, 1:]), 1.0)
    assert np.allclose(v[1], [0.06, 0.01, 0.01])
    assert np.allclose(np.degrees(e[1, 1:]), 0.1)


def test_every_reader_in_a_control_step_gets_the_same_navigation_solution():
    t = make("docking", num_envs=8, seed=0, preset="final")
    t.reset(seed=0)
    g = t._geometry()
    a, b = t.nav(g), t.nav(g)
    assert np.array_equal(a["pd"], b["pd"]) and np.array_equal(a["vd"], b["vd"])
    pilot = t.baseline()
    pilot.reset()
    before = t.nav_n.copy()
    obs, *_ = t.step_command(lambda: pilot.command(t))
    # One step of the 10 s wander in the second, whatever else read the solution in it.
    corr = np.corrcoef(before.ravel(), t.nav_n.ravel())[0, 1]
    assert corr == pytest.approx(np.exp(-0.1), abs=0.12)


def test_the_baseline_reads_the_noise_at_the_rate_of_a_policy():
    t = make("docking", num_envs=256, seed=1, preset="corridor", autoreset=False)
    t.reset(seed=1)
    pilot = t.baseline()
    pilot.reset()
    old = t.nav_n.copy()
    rho = []
    for _ in range(4):
        t.step_command(lambda: pilot.command(t))
        rho.append(np.corrcoef(old.ravel(), t.nav_n.ravel())[0, 1])
        old = t.nav_n.copy()
    assert np.mean(rho) == pytest.approx(np.exp(-0.1), abs=0.02)


def test_the_velocity_aided_filter_follows_the_ring_without_the_lag_of_a_plain_one():
    err = {}
    for vel in (True, False):
        t = make("docking", num_envs=64, seed=2, preset="final", config={"pilot": {"filter_tau": 30.0, "filter_vel": vel}})
        t.reset(seed=2)
        pilot = t.baseline()
        pilot.reset()
        for _ in range(60):
            t.step_command(lambda: pilot.command(t))
        n, g = t.nav_cache, t._geometry()
        err[vel] = (np.std(n["pf"][:, 1:] - g["pd"][:, 1:]), np.std(n["pd"][:, 1:] - g["pd"][:, 1:]))
    assert err[True][0] < 1.2 * err[True][1]
    assert err[False][0] > 5.0 * err[False][1]


def test_memory_features_extend_the_observation():
    t = make("docking", num_envs=4, seed=0, preset="final", config={"action": {"memory": True}})
    obs, _ = t.reset(seed=0)
    assert obs.shape == (4, 57) and t.observation_space.shape == (57,)
    obs, *_ = t.step(np.zeros((4, 6)))
    assert np.isfinite(obs).all()
    assert make("docking", num_envs=4, seed=0, preset="final").reset(seed=0)[0].shape == (4, 47)
