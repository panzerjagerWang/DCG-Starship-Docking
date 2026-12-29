# SPDX-License-Identifier: BSD-3-Clause
"""Computation time of the docking laws per control step, for the computation table of the paper.

    ./intouch.sh scripts/timing.py OUT.json TUNE_SUMMARY.json [PRESET] [SEED] [FLIGHTS]

Flies single flights (one environment, as on a flight computer) from PRESET (corridor) on SEED (101) with every law and
times each control step of the controller, the lateral law with the velocity and attitude loops, the allocation and the
dead zones (``guidance`` and ``inner.track``), with time.perf_counter_ns. Navigation and the simulator are not timed.
The controller runs once per second; the modulator below it runs at 10 Hz and is the same for every law.
All laws run the NumPy prototype of the experiments on one thread; run it pinned to one core (taskset -c N).
The last entries time the arithmetic that DCG adds to a fixed-gain law, the gain (eq. gain) and the six dead zones
(eq. zones), written on scalars, and the linear programs of the predictive law alone.
"""
from __future__ import annotations

import json
import os
import pathlib
import platform
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np  # noqa: E402

import rocket_intouch  # noqa: E402,F401
from rocketsim.tasks import make  # noqa: E402

OUT = pathlib.Path(sys.argv[1])
TUNE = json.loads(pathlib.Path(sys.argv[2]).read_text())
PRESET = sys.argv[3] if len(sys.argv) > 3 else "corridor"
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 101
FLIGHTS = int(sys.argv[5]) if len(sys.argv) > 5 else 2
NOM = {"propellant": [10000.0, 60000.0]}
GUIDE = {"a_brake": 0.002, "v_far": 0.25, "gate": 14.0}
ZONES = {1.0: {"deadband": 1.0, "deadband_near": 0.0, "deadband_cap": 1.0}, 3.0: {"deadband": 3.0, "deadband_near": 2.0, "deadband_cap": 0.5},
         6.0: {"deadband": 6.0, "deadband_near": 2.0, "deadband_cap": 0.5}}
LAWS = {
    "Default fixed gain": ({"k_lat": 0.06, "bearing": 0.0, **ZONES[1.0]}, {"a_brake": 0.003, "v_far": 0.5, "gate": 14.0}),
    "Tuned fixed gain": ({"k_lat": 0.04, "bearing": 0.0, **ZONES[3.0]}, GUIDE),
    "Two-level gain": ({"k_lat": 0.09, **ZONES[TUNE["two_level"]["chosen_zones"]], "law": "two_level", "law_params": TUNE["two_level"]["chosen"]}, GUIDE),
    "ZEM/ZEV": ({"k_lat": 0.09, **ZONES[TUNE["zem"]["chosen_zones"]], "law": "zem", "law_params": TUNE["zem"]["chosen"]}, GUIDE),
    "Predictive": ({"k_lat": 0.09, **ZONES[TUNE["mpc"]["chosen_zones"]], "law": "mpc", "law_params": TUNE["mpc"]["chosen"]}, GUIDE),
    "DCG": ({"k_lat": 0.09, "bearing": 2.0, **ZONES[6.0]}, GUIDE),
}
if os.environ.get("LAWS"):
    LAWS = {k: v for k, v in LAWS.items() if k in os.environ["LAWS"].split(",")}


def stats(ns, period_ms=1000.0):
    a = sorted(x / 1e6 for x in ns)
    q = lambda p: a[min(len(a) - 1, int(round(p * (len(a) - 1))))]  # noqa: E731
    return {"n": len(a), "median_ms": q(0.5), "p99_ms": q(0.99), "max_ms": a[-1], "over_period": sum(x > period_ms for x in a) / len(a)}


def host():
    info = {"node": platform.node(), "machine": platform.machine(), "python": platform.python_version(), "numpy": np.__version__}
    try:
        import scipy
        info["scipy"] = scipy.__version__
    except ImportError:
        pass
    try:
        info["cpu"] = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith(("model name", "Model")))
    except (OSError, StopIteration):
        info["cpu"] = platform.processor()
    m = pathlib.Path("/proc/device-tree/model")
    if m.exists():
        info["board"] = m.read_text(errors="ignore").strip("\x00\n ")
    try:
        info["affinity"] = sorted(os.sched_getaffinity(0))
    except AttributeError:
        pass
    return info


def time_law(pilot_cfg, guide):
    calls, lp = [], []
    for f in range(FLIGHTS):
        cfg = {"start": NOM, "guidance": guide, "pilot": pilot_cfg}
        task = make("docking", num_envs=1, seed=SEED + 1000 * f, preset=PRESET, config=cfg, autoreset=False)
        task.reset(seed=SEED + 1000 * f)
        pilot = task.baseline()
        pilot.reset()
        if hasattr(pilot, "plan"):
            plan = pilot.plan

            def timed_plan(*a, **k):
                t0 = time.perf_counter_ns()
                r = plan(*a, **k)
                lp.append(time.perf_counter_ns() - t0)
                return r
            pilot.plan = timed_plan

        def control(task=task, pilot=pilot):
            g = task._geometry()
            n = task.nav(g)
            t0 = time.perf_counter_ns()
            u = pilot.inner.track(task, g, n, pilot.guidance(task, g, n))
            calls.append(time.perf_counter_ns() - t0)
            return u
        pilot.control = control
        while not task.done.all():
            task.step_command(lambda: pilot.command(task))
    return calls, lp


def kernel_us(fn, n=200000):
    t0 = time.perf_counter_ns()
    for _ in range(n):
        fn()
    return (time.perf_counter_ns() - t0) / n / 1e3


def dcg_kernel(g=120.0, v=0.25, k_max=0.09, c=2.0, u=(0.1, -0.2, 0.05, 0.3, -0.4, 0.2), d=(0.02, 0.03, 0.03, 0.04, 0.04, 0.02)):
    """The gain of DCG and its six dead zones, the arithmetic it adds to a fixed-gain law per control step."""
    k = min(c * v / g, k_max)
    w = 6.0 if g >= 15.0 else 2.0
    out = []
    for i in range(6):
        z = d[i] * w * ((1.0 + g / 100.0) if i >= 3 else 1.0) * (0.5 if (3 <= i <= 4 and g < 15.0) else 1.0)
        z = min(z, 0.5)
        out.append(0.0 if abs(u[i]) < z else u[i])
    return k, out


res = {"host": host(), "preset": PRESET, "seed": SEED, "flights": FLIGHTS, "period_ms": 1000.0, "laws": {}}
for name, (pc, gd) in LAWS.items():
    calls, lp = time_law(pc, gd)
    res["laws"][name] = stats(calls)
    if lp:
        res["laws"][name]["lp"] = stats(lp)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(name, json.dumps(res["laws"][name]), flush=True)
res["dcg_kernel_us"] = kernel_us(dcg_kernel)
OUT.write_text(json.dumps(res, indent=1))
print("kernel", res["dcg_kernel_us"], "us")
