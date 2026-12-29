# SPDX-License-Identifier: BSD-3-Clause
"""Paired tests of the four families of docs/test_families.md.

    python3 scripts/paired_stats.py results/flights results/laws/test results/laws/stats.json

Pairs flights by (seed, environment): the same start, plant dispersions and navigation errors for every law.
Success: exact two-sided McNemar on the discordant flights. Nitrogen: exact two-sided sign test on the flights both laws
completed, with the paired median difference and its 10th and 90th percentiles. Holm within each family. Wilson 95%
intervals on the success rates. 
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

OLD, NEW, OUT = (pathlib.Path(a) for a in sys.argv[1:4])
SETS = ("final", "corridor", "approach")


def mcnemar(a, b):
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    return n10, n01, min(sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2, 1.0)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def wilson(k, n, z=1.959964):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(preset, cond, arm):
    for d in (NEW, OLD):
        f = d / f"{preset}__{cond}__{arm}.json"
        if f.exists():
            r = json.loads(f.read_text())
            return {(x["seed"], x["env"]): x for x in r["flights"]}
    raise FileNotFoundError(f"{preset}__{cond}__{arm}")


def compare(preset, cond, a, b):
    A, B = load(preset, cond, a), load(preset, cond, b)
    keys = sorted(set(A) & set(B))
    assert len(keys) == len(A) == len(B), (preset, cond, a, b, len(A), len(B))
    for k in keys:
        assert abs(A[k]["start_d"] - B[k]["start_d"]) < 0.02, ("starts differ", preset, a, b, k)
    sa = [A[k]["outcome"] == "success" for k in keys]
    sb = [B[k]["outcome"] == "success" for k in keys]
    n10, n01, p = mcnemar(sa, sb)
    both = [k for k, x, y in zip(keys, sa, sb) if x and y]
    d = np.array([A[k]["fuel"] - B[k]["fuel"] for k in both])
    less, more = int((d < 0).sum()), int((d > 0).sum())
    _, _, p_sign = mcnemar([1] * less + [0] * more, [0] * less + [1] * more)
    fa = np.array([A[k]["fuel"] for k in both])
    fb = np.array([B[k]["fuel"] for k in both])
    return {"set": preset, "cond": cond, "a": a, "b": b, "n": len(keys),
            "a_success": int(sum(sa)), "b_success": int(sum(sb)), "a_wilson": wilson(sum(sa), len(keys)), "b_wilson": wilson(sum(sb), len(keys)),
            "a_only": n10, "b_only": n01, "p_success": p,
            "both": len(both), "a_less": less, "a_more": more, "p_nitrogen": p_sign,
            "a_fuel_mean": float(fa.mean()) if both else None, "b_fuel_mean": float(fb.mean()) if both else None,
            "paired_saving_pct": float(100.0 * (1.0 - fa.sum() / fb.sum())) if both else None,
            "diff_median": float(np.median(d)) if both else None,
            "diff_p10": float(np.percentile(d, 10)) if both else None, "diff_p90": float(np.percentile(d, 90)) if both else None}


def family(rows, metrics=("success", "nitrogen")):
    ps = [r["p_" + m] for r in rows for m in metrics]
    adj = holm(ps)
    i = 0
    for r in rows:
        for m in metrics:
            r["holm_" + m] = adj[i]
            i += 1
    return rows


def best_seed(preset, prefix, seeds):
    def key(s):
        F = load(preset, "nominal", f"{prefix}_s{s}")
        ok = [x["fuel"] for x in F.values() if x["outcome"] == "success"]
        return (-len(ok), float(np.mean(ok)) if ok else 1e9)
    return f"{prefix}_s{min(seeds, key=key)}"


arms_f = NEW / "arms.json"
same = json.loads(arms_f.read_text())["same_as"] if arms_f.exists() else {}
name = lambda a: same.get(a, a)  # noqa: E731
res = {}
try:
    res["family1"] = family([compare(p, "nominal", "dcg", b) for p in SETS for b in ("two_level", "zem", "mpc")])
    res["family2"] = family([compare("corridor", "nav_x3", "dcg", b) for b in ("fixed", "two_level", "zem", "mpc")], ("success",))
    f3 = []
    for law in ("fixed", "two_level", "zem", "mpc", "dcg"):
        for p in SETS:
            if law == "dcg":
                f3.append(compare(p, "nominal", "dcg", "abl_far"))
            else:
                f3.append(compare(p, "nominal", name(f"{law}_split"), name(f"{law}_uni")))
    res["family3"] = family(f3)
except FileNotFoundError as e:
    print("families 1 to 3 incomplete:", e)
try:
    f5 = [compare(p, "nominal", "dcg", "zem_profile") for p in SETS]
    nav = compare("corridor", "nav_x3", "dcg", "zem_profile")
    ps = [r["p_" + m] for r in f5 for m in ("success", "nitrogen")] + [nav["p_success"]]
    adj = holm(ps)
    for i, r in enumerate(f5):
        r["holm_success"], r["holm_nitrogen"] = adj[2 * i], adj[2 * i + 1]
    nav["holm_success"] = adj[-1]
    res["family5"] = f5 + [nav]
except FileNotFoundError as e:
    print("family 5 incomplete:", e)
f4 = [compare(p, "nominal", "dcg", b) for p in SETS for b in ("default", "fixed")]
for p in SETS:
    for prefix, seeds in (("rp_dcg", (40, 41, 42, 43)), ("rp_dflt", (40, 41, 42, 43)), ("e2e", (0, 300, 400))):
        f4.append(compare(p, "nominal", "dcg64", best_seed(p, prefix, seeds)))
res["family4"] = family(f4)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, indent=1))
for fam, rows in res.items():
    print("==", fam)
    for r in rows:
        r.setdefault("holm_nitrogen", float("nan")) if r["cond"] == "nav_x3" else None
        print(f"{r['set'][:4]} {r['cond'][:6]} {r['a']:>16} vs {r['b']:<16} S {r['a_success']}/{r['b_success']} of {r['n']} "
              f"({r['a_only']}:{r['b_only']}, holm {r['holm_success']:.3g})"
              + (f"  N {r['a_fuel_mean']:.0f}/{r['b_fuel_mean']:.0f} save {r['paired_saving_pct']:.1f}% less:more {r['a_less']}:{r['a_more']} holm {r['holm_nitrogen']:.3g}"
                 if r["both"] and "holm_nitrogen" in r else ""))
