# SPDX-License-Identifier: BSD-3-Clause
"""Numbers of the open-benchmark experiment for the paper and the video, from the files of scripts/afrl_docking.py
and scripts/afrl_ppo.py.

    python scripts/afrl_summary.py      # writes results/afrl/summary.json

Velocity change and time are means over the docked episodes. A paired saving compares the episodes that both laws
docked, as 100 x mean(base - law) / mean(base), the definition of the paper's paired nitrogen saving.
PPO is reported on the validation episodes, because no PPO run docked in any of them.
"""
import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1] / "results" / "afrl"
N_ORB = 0.001027
PPO_RUNS = ("ppo_s1", "ppo_s2", "ppo_s3", "ppo_afrl_s1", "ppo_afrl_s2", "ppo_afrl_s3")


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def paired(a, b):
    """Saving of law a against base b over the episodes both docked, in percent, with the paired difference in m/s."""
    ea, eb = a["per_episode"], b["per_episode"]
    assert ea["seed"] == eb["seed"]
    pa = [(x, y) for x, y, sa, sb in zip(ea["dv"], eb["dv"], ea["status"], eb["status"]) if sa == sb == "Success"]
    la, lb = np.array(pa).T
    diff = lb - la
    half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
    return dict(pct=float(100.0 * diff.mean() / lb.mean()), pairs=len(pa), below=float(100.0 * (la < lb).mean()),
                diff=float(diff.mean()), lo=float(diff.mean() - half), hi=float(diff.mean() + half))


def limit(d):
    return 0.2 + 2.0 * N_ORB * (d - 0.5)


def recorded(name, x0):
    """Per recorded episode (the first 40 test episodes): last second above the speed limit and peak lateral offset
    from the approach axis, the line of sight at the start."""
    z = np.load(ROOT / f"{name}_0.traj.npz")
    last, peak = [], []
    for i in range(len(z.files)):
        x = z[f"arr_{i}"]
        d = np.linalg.norm(x[:, :3], axis=1)
        over = np.flatnonzero(np.linalg.norm(x[:, 3:6], axis=1) > limit(d))
        last.append(int(over.max()) + 1 if len(over) else 0)
        e = x0[i, :3] / np.linalg.norm(x0[i, :3])
        p = x[:, :3]
        peak.append(float(np.linalg.norm(p - (p @ e)[:, None] * e, axis=1).max()))
    return np.array(last), np.array(peak)


def check():
    """Largest gap between the replica and the benchmark, scripts/afrl_docking.py check with the selected settings."""
    text = (ROOT / "check_selected.log").read_text()
    dv = max(float(x) for x in re.findall(r"dv max \|replica - benchmark\| = ([0-9.e+-]+)", text))
    same = re.findall(r"same status: (\d+) of (\d+)", text)
    assert all(a == b for a, b in same)
    return dict(dv=dv, n=int(same[0][1]), laws=len(same))


def row(r):
    return dict(n=r["n"], success=r["success"], dv=r["dv"], t=r["t"], viol=r["viol"], status=r["status"])


def main():
    dcg, fixed = load("test_dcg"), load("test_fixed")
    out = dict(dcg=row(dcg), fixed=row(fixed))
    out["params"] = dict(dcg=dcg["params"], fixed=fixed["params"])
    out["save"] = dict(fixed=paired(dcg, fixed))
    st = np.load(ROOT / "starts_test.npz")
    assert list(st["seeds"]) == dcg["per_episode"]["seed"]
    x0 = st["x0"]
    d0 = np.linalg.norm(x0[:, :3], axis=1)
    assert dcg["params"]["v_c"] == dcg["params"]["v_far"] == fixed["params"]["v_c"]
    # Velocity change to turn the start velocity into the closing velocity along the axis, in the metric of dv.
    cost = np.abs(-dcg["params"]["v_c"] * x0[:, :3] / d0[:, None] - x0[:, 3:]).sum(1)
    out["starts"] = dict(fast=float(100.0 * (np.linalg.norm(x0[:, 3:], axis=1) > limit(d0)).mean()),
                         cost=float(cost.mean()), share=float(100.0 * cost.mean() / dcg["dv"]))
    rec = {law: recorded(f"test_{law}", x0) for law in ("dcg", "fixed")}
    shown = int(np.argmax(rec["dcg"][0]))       # the recorded episode with the longest time above the limit under DCG
    out["excess"] = {law: dict(last_s=int(r[0].max()), shown_s=int(r[0][shown]), offset=float(np.median(r[1])),
                               episodes=len(r[0])) for law, r in rec.items()}
    out["shown"] = shown
    out["check"] = check()
    out["val"] = {}
    for law in ("dcg", "fixed"):
        s = load(f"search4_{law}")
        assert s["best"]["params"] == out["params"][law]
        out["val"][law] = dict(success=s["best"]["success"], dv=s["best"]["dv"], t=s["best"]["t"], configs=len(s["rows"]))
    ppo = {r: load(f"val_{r}") for r in PPO_RUNS}
    status = {}
    for r in ppo.values():
        for k, v in r["status"].items():
            status[k] = status.get(k, 0) + v
    out["ppo_val"] = dict(runs={k: row(r) for k, r in ppo.items()}, episodes=sum(r["n"] for r in ppo.values()),
                          docked=status.get("Success", 0), status=status)
    train = {}
    for r in PPO_RUNS:
        log = json.loads((ROOT / f"{r}_log.json").read_text())
        train[r] = dict(steps=log[-1]["steps"], seconds=log[-1]["t"])
    out["train"] = train
    (ROOT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("dcg", "fixed", "save", "excess", "check")}, indent=1))
    print("ppo", out["ppo_val"]["episodes"], "validation episodes, docked", out["ppo_val"]["docked"], out["ppo_val"]["status"])


if __name__ == "__main__":
    main()
