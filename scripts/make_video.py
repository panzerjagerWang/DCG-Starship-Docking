# SPDX-License-Identifier: BSD-3-Clause
"""Replay a recorded docking as an MP4: the station and the ship to scale, with a close
view of the interface and the live contact readings.

    ./intouch.sh scripts/make_video.py runs/x/traj.npz runs/x/docking.mp4 [--env 0] [--seconds 40]
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rocket_intouch.station import CAPSULES, StationParams  # noqa: E402

BG, INK, INK2, GRID = "#0f1115", "#f0efec", "#c3c2b7", "#2a2c31"
SHIP, STATION, PORT, TRAIL = "#d7dadd", "#8a8f98", "#3987e5", "#3987e5"
PORT_B = np.array(StationParams().port)


def rotmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def ship_outline(pd, q_rel, L, side=1):
    """Ship silhouette in the docking frame, side view (x along the port axis, one lateral
    axis), from the ring back: a cylinder and a tapered nose."""
    R = rotmat(q_rel)
    ring = pd
    pts = []
    for s, r in [(0, 0.8), (-12, 4.5), (-52, 4.5)]:
        pts.append((s, r))
    pts = pts + [(s, -r) for s, r in pts[::-1]]
    out = []
    for s, r in pts:
        b = np.zeros(3)
        b[0] = s
        b[side] = r
        out.append(ring + R @ b)
    return np.array(out)


def station_lines(side):
    """Station capsules in the docking frame relative to the port (x_D = -X, y_D = Y, z_D = -Z)."""
    D = np.array([-1.0, 1.0, -1.0])
    lines = []
    for a, b, r in CAPSULES:
        a, b = (np.array(a) - PORT_B) * D, (np.array(b) - PORT_B) * D
        lines.append((a[[0, side]], b[[0, side]], r))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traj")
    ap.add_argument("out")
    ap.add_argument("--env", type=int, default=0, help="environment to show; -1: the first success")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--fps", type=int, default=24)
    a = ap.parse_args()
    d = np.load(a.traj, allow_pickle=True)
    i = a.env if a.env >= 0 else int(np.argmax(d["outcome"] == 1))
    alive = d["alive"][:, i]
    n = int(alive.sum())
    t = d["t"][:n, i]
    pd, vd, e, wd = d["pd"][:n, i], d["vd"][:n, i], d["e"][:n, i], d["wd"][:n, i]
    q, fuel, gap, rho = d["q_rel"][:n, i], d["fuel"][:n, i], d["gap"][:n, i], d["rho"][:n, i]
    frames = min(int(a.seconds * a.fps), n)
    idx = np.unique(np.linspace(0, n - 1, frames).astype(int))
    import imageio_ffmpeg
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    wide = fig.add_axes([0.05, 0.10, 0.60, 0.80], facecolor=BG)
    close = fig.add_axes([0.70, 0.46, 0.27, 0.44], facecolor=BG)
    close.set_aspect("equal")
    hud = fig.add_axes([0.70, 0.08, 0.27, 0.32], facecolor=BG)
    hud.axis("off")
    writer = imageio_ffmpeg.write_frames(a.out, (1280, 720), fps=a.fps, codec="libx264", pix_fmt_out="yuv420p",
                                         macro_block_size=1, quality=8)
    writer.send(None)
    side = 2
    st_lines = station_lines(side)
    outcome = str(d["outcomes"][int(d["outcome"][i])])
    for k in idx:
        for ax in (wide, close):
            ax.cla()
            ax.set_facecolor(BG)
            ax.tick_params(colors=INK2, labelsize=8)
            for s in ax.spines.values():
                s.set_color(GRID)
            ax.set_aspect("equal")
        rg = max(float(abs(gap[k])), 20.0)
        xl = -max(rg * 1.15 + 60.0, 90.0)
        pt_per_m = 553.0 / (60.0 - xl)      # axes width in points over the span, so capsules are to scale
        for pa, pb, r in st_lines:
            wide.plot([pa[0], pb[0]], [pa[1], pb[1]], color=STATION, lw=2.0 * r * pt_per_m, solid_capstyle="round")
        # PMA-2 and IDA-2 between Harmony and the port (not an obstacle in the collision model).
        wide.plot([0.0, PORT_B[0] - 15.8], [0.0, 0.0], color=STATION, lw=2.0 * 0.8 * pt_per_m, solid_capstyle="butt")
        wide.plot(pd[: k + 1, 0], pd[: k + 1, side], color=TRAIL, lw=1.0, alpha=0.7)
        o = ship_outline(pd[k], q[k], 27.0, side)
        wide.fill(o[:, 0], o[:, side], color=SHIP, zorder=4)
        wide.plot([0], [0], "o", color=PORT, ms=5, zorder=5)
        wide.set_xlim(xl, 60.0)
        hgt = (60.0 - xl) * 0.375
        wide.set_ylim(-hgt, hgt)
        wide.set_xlabel("along the port axis, ahead of the station  [m]   (flight direction of the station: left)", color=INK2, fontsize=9)
        wide.set_ylabel("radial: zenith up  [m]", color=INK2, fontsize=9)
        wide.set_title(f"Starship docking with the ISS (IDA-2, Harmony forward)    T+{t[k]:6.0f} s", color=INK, loc="left", fontsize=12, fontweight="bold")
        # Close view on the interface: port plane and ring, seen along the axis.
        lim = 0.3 if abs(gap[k]) < 3 else max(1.0, 0.6 * rho[k] + 0.3)
        ang = np.linspace(0, 2 * np.pi, 100)
        close.plot(0.10 * np.cos(ang), 0.10 * np.sin(ang), color=PORT, lw=1.2, ls=(0, (3, 3)))
        close.plot(pd[k, 1], pd[k, 2], "o", color=SHIP, ms=9, zorder=4)
        close.plot(pd[max(0, k - 80): k + 1, 1], pd[max(0, k - 80): k + 1, 2], color=TRAIL, lw=1.0, alpha=0.8)
        close.axhline(0, color=GRID, lw=0.6)
        close.axvline(0, color=GRID, lw=0.6)
        close.set_xlim(-lim, lim)
        close.set_ylim(-lim, lim)
        close.set_title("Ring relative to the port axis  [m]\ndashed: 0.10 m limit", color=INK2, loc="left", fontsize=9)
        hud.cla()
        hud.axis("off")
        lines = [("distance to port plane", f"{gap[k]:8.2f} m"), ("radial offset", f"{rho[k]:8.3f} m"),
                 ("closing speed", f"{vd[k, 0]:8.3f} m/s"), ("lateral speed", f"{np.hypot(vd[k, 1], vd[k, 2]):8.4f} m/s"),
                 ("attitude error", f"{np.degrees(np.linalg.norm(e[k])):8.2f} deg"),
                 ("rate error", f"{np.degrees(np.linalg.norm(wd[k])):8.3f} deg/s"), ("nitrogen used", f"{fuel[k]:8.1f} kg")]
        for j, (nm, v) in enumerate(lines):
            hud.text(0.0, 0.95 - j * 0.125, nm, color=INK2, fontsize=10, transform=hud.transAxes, va="top")
            hud.text(1.0, 0.95 - j * 0.125, v, color=INK, fontsize=10, family="monospace", transform=hud.transAxes, ha="right", va="top")
        if k == idx[-1]:
            hud.text(0.0, 0.0, f"outcome: {outcome}", color=INK, fontsize=12, fontweight="bold", transform=hud.transAxes)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        writer.send(buf.tobytes())
    last = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    for _ in range(a.fps * 2):
        writer.send(last.tobytes())
    writer.close()
    print("wrote", pathlib.Path(a.out).resolve(), "frames", len(idx), "outcome", outcome)


if __name__ == "__main__":
    main()
