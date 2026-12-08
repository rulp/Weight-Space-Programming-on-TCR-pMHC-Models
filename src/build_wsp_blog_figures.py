#!/usr/bin/env python3
"""Download/cache WSP blog assets and render 4 clean static figures for Slides 2-5."""

import json
import math
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.transforms import Affine2D
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "results" / "wsp_blog_raw"
OUT_DIR = ROOT / "results"
BASE_URL = "https://rikiyat.github.io/blog/weight-space-programming/"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
})

ASSETS = {
    "breakout.gif": "assets/which_game/breakout.gif",
    "exp1_games.json": "assets/traces/exp1_games.json",
    "exp1_diffusion.json": "assets/traces/exp1_diffusion.json",
    "exp3_car.json": "assets/traces/exp3_car.json",
    "carjump_scene.svg": "assets/carjump_scene.svg",
    "exp4_write.json": "assets/traces/exp4_write.json",
}


def ensure_assets():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname, rel in ASSETS.items():
        p = RAW_DIR / fname
        if not p.exists():
            req = urllib.request.Request(BASE_URL + rel, headers={"User-Agent": "Mozilla/5.0"})
            p.write_bytes(urllib.request.urlopen(req, timeout=25).read())


def build_exp1_breakout():
    """Render 2x2 grid of 4 active gameplay frames from assets/which_game/breakout.gif."""
    im = Image.open(RAW_DIR / "breakout.gif")
    frames = []
    for i in range(im.n_frames):
        im.seek(i)
        frames.append(np.array(im.convert("RGB")))

    # Choose 4 active gameplay frames across the episode (skip frame 0 if it's an intro/hold frame)
    picks = [
        (2, "Early rally (frame 2)"),
        (28, "Brick hit (frame 28)"),
        (64, "Mid-game (frame 64)"),
        (102, "Late rally (frame 102)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(5.8, 6.0), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Exp. 1 — Breakout Policy Gameplay (from breakout.gif)",
        fontsize=11.5, fontweight="bold", color="#111111", y=0.975,
    )

    for ax, (fidx, label) in zip(axes.flat, picks):
        ax.imshow(frames[fidx], interpolation="nearest")
        ax.set_title(label, fontsize=9.5, color="#222222", pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.9)

    fig.text(
        0.5, 0.018,
        "10×10 grid (8×8 playable) · Green = bricks (rows 1–3) · Red = ball · Yellow = paddle (row 8)",
        ha="center", va="bottom", fontsize=7.6, color="#555555",
    )
    plt.subplots_adjust(left=0.04, right=0.96, top=0.90, bottom=0.07, wspace=0.08, hspace=0.18)
    out = OUT_DIR / "wsp_exp1_breakout.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out}")


def build_exp2_circles():
    """Render exact 6 DDPM 12x12 samples + Astra's 12x12 green outline drawing."""
    data = json.loads((RAW_DIR / "exp1_diffusion.json").read_text())
    item = data["items"][0]
    assert item["label"] == "Circles"
    samples = [np.array(s, dtype=float) for s in item["samples"]]
    assert len(samples) == 6 and samples[0].shape == (12, 12)

    # Parse Astra's 12x12 ASCII drawing
    pre_text = next(b["pre"] for b in item["brief"] if "pre" in b)
    rows = [line.strip() for line in pre_text.strip().splitlines()]
    drawn = np.array([[1.0 if ch == "#" else 0.0 for ch in r] for r in rows], dtype=float)
    assert drawn.shape == (12, 12)

    fig = plt.figure(figsize=(5.8, 6.0), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Exp. 2 — Circles: Model Output vs. Astra's Weight Reading",
        fontsize=11.3, fontweight="bold", color="#111111", y=0.975,
    )

    # Top block: 2x3 grid of 6 filled white samples on black
    fig.text(
        0.5, 0.915,
        "The diffusion model generates (6 true 12×12 samples — filled white disks):",
        ha="center", va="center", fontsize=9.4, fontweight="bold", color="#222222",
    )
    gs_top = fig.add_gridspec(2, 3, left=0.13, right=0.87, top=0.885, bottom=0.505, wspace=0.14, hspace=0.14)
    for i, s in enumerate(samples):
        ax = fig.add_subplot(gs_top[i // 3, i % 3])
        ax.imshow(s, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.8)

    # Divider line
    fig.lines.append(plt.Line2D([0.08, 0.92], [0.47, 0.47], transform=fig.transFigure, color="#DDDDDD", lw=1.0))

    # Bottom block: Astra's green outline drawing
    fig.text(
        0.5, 0.435,
        "Astra's drawing from raw weights (hollow 1-px outline, no forward pass):",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#118659",
    )
    ax_d = fig.add_axes([0.31, 0.085, 0.38, 0.32])
    rgb = np.zeros((12, 12, 3), dtype=float)
    # Blog green #118659 -> (17, 134, 89) / 255
    rgb[drawn > 0.5] = [17 / 255.0, 134 / 255.0, 89 / 255.0]
    ax_d.imshow(rgb, interpolation="nearest")
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    for sp in ax_d.spines.values():
        sp.set_edgecolor("#118659")
        sp.set_linewidth(1.2)

    fig.text(
        0.5, 0.02,
        "Hollow-outline error proves Astra read W3 edge arcs directly rather than simulating forward passes.",
        ha="center", va="bottom", fontsize=7.6, color="#555555", style="italic",
    )

    out = OUT_DIR / "wsp_exp2_circles.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out}")


def _draw_kinetix_car(ax, body_xy, body_deg, rw_xy, rw_deg, fw_xy, fw_deg,
                      body_edge="#262b31", body_lw=1.2, alpha=1.0, zorder=5):
    """Draw Kinetix car body + 2 wheels using exact geometry from carjump_scene.svg."""
    # Car body polygon: (+/-0.3325, +/-0.11)
    poly_pts = np.array([
        [0.3325, 0.11], [0.3325, -0.11], [-0.3325, -0.11], [-0.3325, 0.11]
    ])
    rad = math.radians(body_deg)
    R = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    pts_w = poly_pts @ R.T + np.array(body_xy)
    ax.add_patch(patches.Polygon(
        pts_w, closed=True, facecolor="#a3a8ae", edgecolor=body_edge,
        linewidth=body_lw, alpha=alpha, zorder=zorder,
    ))

    # Rear wheel (gray, r=0.22853) & Front wheel (green, r=0.22006)
    for (wx, wy), deg, r, fc in [
        (rw_xy, rw_deg, 0.22853, "#a3a8ae"),
        (fw_xy, fw_deg, 0.22006, "#14a83a"),
    ]:
        ax.add_patch(patches.Circle(
            (wx, wy), radius=r, facecolor=fc, edgecolor="#262b31",
            linewidth=0.9, alpha=alpha, zorder=zorder + 1,
        ))
        wrad = math.radians(deg)
        sx = wx + (0.9 * r) * math.cos(wrad)
        sy = wy + (0.9 * r) * math.sin(wrad)
        ax.plot([wx, sx], [wy, sy], color="#262b31", lw=1.1, alpha=alpha, zorder=zorder + 2)
        ax.add_patch(patches.Circle(
            (wx, wy), radius=0.027, facecolor="#262b31", edgecolor="none",
            alpha=alpha, zorder=zorder + 3,
        ))


def build_exp4_carjump():
    """Parse exact scene geometry & trajectories from assets/carjump_scene.svg."""
    tree = ET.parse(RAW_DIR / "carjump_scene.svg")
    root = tree.getroot()
    ns = {"svg": "http://www.w3.org/2000/svg"}
    anims = root.findall(".//svg:animateTransform", ns)
    assert len(anims) == 14

    def parse_tr(idx):
        return [tuple(map(float, v.split())) for v in anims[idx].attrib["values"].split(";")]

    def parse_rot(idx):
        return [float(v) for v in anims[idx].attrib["values"].split(";")]

    box_xy, box_rot = parse_tr(0), parse_rot(1)
    ppo_b, ppo_br = parse_tr(2), parse_rot(3)
    ppo_rw, ppo_rwr = parse_tr(4), parse_rot(5)
    ppo_fw, ppo_fwr = parse_tr(6), parse_rot(7)

    ast_b, ast_br = parse_tr(8), parse_rot(9)
    ast_rw, ast_rwr = parse_tr(10), parse_rot(11)
    ast_fw, ast_fwr = parse_tr(12), parse_rot(13)

    fig, ax = plt.subplots(figsize=(11.8, 3.65), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f4f5f7")

    # Exact static world geometry from carjump_scene.svg (world coords: x in [-0.08, 5.08], y in [0.14, 1.74])
    # Ground (extended across full width to eliminate side corner notches)
    ax.add_patch(patches.Rectangle((-0.20, 0.10), 5.40, 0.30, facecolor="#50555b", edgecolor="none", zorder=1))
    # Left & right walls
    ax.add_patch(patches.Rectangle((-0.20, 0.30), 0.20, 1.60, facecolor="#50555b", edgecolor="none", zorder=1))
    ax.add_patch(patches.Rectangle((5.00, 0.30), 0.20, 1.60, facecolor="#50555b", edgecolor="none", zorder=1))
    # Angled ramp
    ramp = np.array([[1.98, 0.8175], [2.5535, 0.4074], [2.475, 0.2975], [1.9015, 0.7076]])
    ax.add_patch(patches.Polygon(ramp, closed=True, facecolor="#50555b", edgecolor="none", zorder=2))
    # Red hazard strip
    red_strip = np.array([[2.065, 0.4525], [2.065, 0.3525], [1.18, 0.3525], [1.18, 0.4525]])
    ax.add_patch(patches.Polygon(red_strip, closed=True, facecolor="#dc4242", edgecolor="none", zorder=2))

    # Blue goal box (at end position idx=73)
    bx, by = box_xy[-1]
    brad = math.radians(box_rot[-1])
    Rb = np.array([[math.cos(brad), -math.sin(brad)], [math.sin(brad), math.cos(brad)]])
    bpoly = np.array([[0.2075, 0.3825], [0.2075, -0.3825], [-0.2075, -0.3825], [-0.2075, 0.3825]]) @ Rb.T + np.array([bx, by])
    ax.add_patch(patches.Polygon(bpoly, closed=True, facecolor="#1c6fcf", edgecolor="#262b31", linewidth=1.0, zorder=3))

    # Plot PPO faded red trajectory & stalled car (idx=80)
    ppo_arr = np.array(ppo_b)
    ax.plot(ppo_arr[:35, 0], ppo_arr[:35, 1], color="#d93a4b", ls="--", lw=2.2, alpha=0.80, zorder=4,
            label="PPO baseline (1B steps): 0% success — stalls on ramp")
    _draw_kinetix_car(ax, ppo_b[80], ppo_br[80], ppo_rw[80], ppo_rwr[80], ppo_fw[80], ppo_fwr[80],
                      body_edge="#d93a4b", body_lw=1.8, alpha=0.38, zorder=5)

    # Plot Astra green trajectory: reverse (0..23) + forward launch & jump (23..73)
    ast_arr = np.array(ast_b)
    ax.plot(ast_arr[:24, 0], ast_arr[:24, 1], color="#118659", ls=":", lw=2.2, alpha=0.85, zorder=6)
    ax.plot(ast_arr[23:, 0], ast_arr[23:, 1], color="#118659", ls="-", lw=2.6, alpha=0.95, zorder=6,
            label="After Astra's edit (3.5% weights): 100% success (1,024 / 1,024)")

    # Directional arrows along Astra trajectory
    ax.annotate("", xy=(ast_arr[16, 0], ast_arr[16, 1]), xytext=(ast_arr[10, 0], ast_arr[10, 1]),
                arrowprops=dict(arrowstyle="-|>", color="#118659", lw=2.0), zorder=7)
    ax.annotate("", xy=(ast_arr[42, 0], ast_arr[42, 1]), xytext=(ast_arr[36, 0], ast_arr[36, 1]),
                arrowprops=dict(arrowstyle="-|>", color="#118659", lw=2.2), zorder=7)
    ax.annotate("", xy=(ast_arr[64, 0], ast_arr[64, 1]), xytext=(ast_arr[58, 0], ast_arr[58, 1]),
                arrowprops=dict(arrowstyle="-|>", color="#118659", lw=2.2), zorder=7)

    # Ghost car at reverse peak (idx=23), ghost car mid-air over red strip (idx=64), solid car at goal (idx=73)
    _draw_kinetix_car(ax, ast_b[23], ast_br[23], ast_rw[23], ast_rwr[23], ast_fw[23], ast_fwr[23],
                      body_edge="#118659", body_lw=1.3, alpha=0.32, zorder=6)
    _draw_kinetix_car(ax, ast_b[64], ast_br[64], ast_rw[64], ast_rwr[64], ast_fw[64], ast_fwr[64],
                      body_edge="#118659", body_lw=1.3, alpha=0.45, zorder=7)
    _draw_kinetix_car(ax, ast_b[73], ast_br[73], ast_rw[73], ast_rwr[73], ast_fw[73], ast_fwr[73],
                      body_edge="#118659", body_lw=1.6, alpha=1.0, zorder=9)

    # Start marker
    ax.scatter([2.80], [0.725], s=42, color="#222222", zorder=10)
    ax.text(2.80, 0.87, "Start", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#222222", zorder=11)

    # Step labels (carefully placed in open space)
    ax.text(4.20, 1.15, "① Reverse run-up\n(to x ≈ 4.5)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#118659",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#118659", lw=0.8, alpha=0.92), zorder=12)
    ax.text(1.52, 1.54, "② Full-throttle launch\nover ramp & red strip", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#118659",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#118659", lw=0.8, alpha=0.92), zorder=12)
    ax.text(0.54, 1.32, "③ Override off (x < 0.95)\n→ hits blue goal", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color="#1c6fcf",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#1c6fcf", lw=0.8, alpha=0.92), zorder=12)
    ax.text(2.60, 1.34, "PPO stuck\non ramp", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color="#d93a4b",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#d93a4b", lw=0.8, alpha=0.92), zorder=12)
    ax.annotate("", xy=(2.20, 1.01), xytext=(2.50, 1.24),
                arrowprops=dict(arrowstyle="->", color="#d93a4b", lw=1.1), zorder=11)

    ax.text(1.62, 0.25, "Red hazard strip", ha="center", va="center", fontsize=8.2, fontweight="bold", color="white", zorder=11)
    ax.text(0.22, 0.25, "Goal", ha="center", va="center", fontsize=8.2, fontweight="bold", color="white", zorder=11)

    ax.set_xlim(-0.08, 5.08)
    ax.set_ylim(0.14, 1.74)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#c9cdd2")
        sp.set_linewidth(1.0)

    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.8)
    fig.suptitle(
        "Exp. 4 — Kinetix Car-on-Ramp Trajectories (reconstructed from carjump_scene.svg)",
        fontsize=11.0, fontweight="bold", color="#111111", y=0.975,
    )
    plt.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.03)
    out = OUT_DIR / "wsp_exp4_carjump.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out}")


def build_exp5_breakout():
    """Decode MinAtar Breakout HandPlay frames + plot PPO vs Astra score bar chart."""
    data = json.loads((RAW_DIR / "exp4_write.json").read_text())
    item = data["items"][0]
    assert item["label"] == "Breakout"
    play = item["play"]

    B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    DEC = {c: i for i, c in enumerate(B64)}
    ORDER = ["player", "projectile", "danger", "reward", "gauge", "trail"]
    COL = {
        "player": "#4c8dff",
        "projectile": "#f4f6ff",
        "danger": "#ff5468",
        "reward": "#ffc23d",
        "gauge": "#36d399",
        "trail": "#8d9cbf",
    }
    channels = play["channels"]
    bit = {o: 1 << channels.index(o) for o in ORDER}

    frames_enc = play["frames"]
    rewards = play["rewards"]
    T = len(frames_enc)
    cur = np.zeros(100, dtype=np.uint8)
    cum = np.zeros(T, dtype=float)
    picks = [18, 220, 9950]
    saved_grids = {}

    for t, f in enumerate(frames_enc):
        for k in range(0, len(f), 3):
            idx = DEC[f[k]] * 64 + DEC[f[k + 1]]
            cur[idx] = DEC[f[k + 2]]
        if t > 0:
            cum[t] = cum[t - 1] + float(rewards.get(str(t - 1), 0.0))
        if t in picks:
            saved_grids[t] = cur.copy()

    assert int(round(cum[-1])) == int(round(play["score"])) == 642

    fig = plt.figure(figsize=(5.8, 6.0), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Exp. 5 — Zero-Shot MinAtar Breakout Policy",
        fontsize=11.5, fontweight="bold", color="#111111", y=0.975,
    )

    # Top row: 3 decoded 10x10 HandPlay gameplay snapshots
    fig.text(
        0.5, 0.915,
        "Recorded episode of Astra's zero-shot weights (score 642 over 10,000 steps):",
        ha="center", va="center", fontsize=9.0, fontweight="bold", color="#222222",
    )
    gs_top = fig.add_gridspec(1, 3, left=0.05, right=0.95, top=0.86, bottom=0.55, wspace=0.14)
    for ax_i, t in enumerate(picks):
        ax = fig.add_subplot(gs_top[0, ax_i])
        ax.set_facecolor("#0b1020")
        g = saved_grids[t]
        for q in range(100):
            m = int(g[q])
            if not m:
                continue
            name = next((o for o in ORDER if m & bit[o]), None)
            if name is None:
                continue
            x = q % 10
            y = q // 10
            pad = 0.30 if name == "trail" else 0.08
            alpha = 0.55 if name == "trail" else 1.0
            ax.add_patch(patches.Rectangle(
                (x + pad, y + pad), 1 - 2 * pad, 1 - 2 * pad,
                facecolor=COL[name], edgecolor="none", alpha=alpha,
            ))
        ax.set_xlim(0, 10)
        ax.set_ylim(10, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Step {t:,}\nScore: {int(cum[t])}", fontsize=8.8, color="#222222", pad=4)
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.8)

    # Compact color legend for the 10x10 grid
    legend_handles = [
        patches.Patch(facecolor="#4c8dff", label="Paddle"),
        patches.Patch(facecolor="#f4f6ff", edgecolor="#999999", label="Ball"),
        patches.Patch(facecolor="#8d9cbf", alpha=0.7, label="Trail"),
        patches.Patch(facecolor="#ffc23d", label="Bricks"),
    ]
    fig.legend(
        handles=legend_handles, loc="center", bbox_to_anchor=(0.5, 0.505),
        ncol=4, frameon=False, fontsize=8.3, handlelength=1.1, columnspacing=1.2,
    )

    # Bottom half: Mean 1,000-episode Breakout score comparison bar chart
    ax_b = fig.add_axes([0.27, 0.11, 0.68, 0.31])
    labels = ["PPO\n(100M steps)", "PPO\n(500M steps)", "Astra\n(one-shot, 0 grad)"]
    scores = [15.8, 25.3, 517.4]
    colors = ["#8A94A6", "#5D697A", "#118659"]
    y_pos = np.arange(len(labels))
    bars = ax_b.barh(y_pos, scores, height=0.56, color=colors, edgecolor="none")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels, fontsize=8.8, color="#222222")
    ax_b.set_xlim(0, 740)
    ax_b.set_xlabel("Mean Breakout Score (1,000 episodes, sticky actions = 0.1)", fontsize=8.6, color="#333333")
    ax_b.set_title("MinAtar Breakout: Astra vs. PPO", fontsize=9.8, fontweight="bold", color="#111111", pad=6)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(axis="x", linestyle="--", alpha=0.35, color="#AAAAAA")
    ax_b.set_axisbelow(True)

    for bar, val in zip(bars, scores):
        suffix = "  (20.5×)" if val > 500 else ""
        ax_b.text(
            val + 10, bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}{suffix}",
            va="center", ha="left", fontsize=9.0,
            fontweight="bold" if val > 500 else "normal",
            color="#118659" if val > 500 else "#222222",
        )

    out = OUT_DIR / "wsp_exp5_breakout.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    ensure_assets()
    build_exp1_breakout()
    build_exp2_circles()
    build_exp4_carjump()
    build_exp5_breakout()


if __name__ == "__main__":
    main()
