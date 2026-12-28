"""Generate R4 Figure 1: Schematic of the Conceptor-enhanced Transfer Reservoir Computing (CT-RC) framework.

Exports 450 DPI PNG, vector PDF, and editable SVG.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as Curve
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSET = REPO_ROOT / "artifacts" / "fig1_assets" / "fig1_source_collage.png"
DEFAULT_OUT = REPO_ROOT / "outputs" / "figures"

SIZE_IN = (7.0, 6.00)
DPI = 450
GREEN, BLUE, PURPLE, CHARCOAL = "#2E7D32", "#1B6CA8", "#6A3D9A", "#222222"
INK, RULE = "#152636", "#CAD6DE"
MODES = ("Level walking", "Slope ascent", "Slope descent", "Stair ascent", "Stair descent")
Point = tuple[float, float]


def load_source_collage(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def set_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.0,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "savefig.bbox": None,
        "path.simplify": False,
    })


def label(ax: Axes, x: float, y: float, text: str, size: float = 9.0, *,
          color: str = INK, bold: bool = False, align: str = "center",
          baseline: bool = False) -> None:
    ax.text(x, y, text, ha=align, va="baseline" if baseline else "center",
            color=color, fontsize=size, fontweight="bold" if bold else "normal",
            linespacing=1.22, zorder=8)


def line(ax: Axes, points: list[Point] | np.ndarray, color: str = INK,
         width: float = 0.9, dashed: bool = False) -> None:
    ax.plot(*np.asarray(points).T, color=color, lw=width, clip_on=False,
            linestyle=(0, (2.6, 2.4)) if dashed else "-", zorder=3)


def circle(ax: Axes, p: Point, radius: float, fill: str, edge: str = "none",
           width: float = 0.9, z: int = 4) -> None:
    ax.add_patch(Circle(p, radius, facecolor=fill, edgecolor=edge, lw=width, zorder=z))


def arrow(ax: Axes, a: Point, b: Point, color: str = INK, *,
          head: float = 3.8, width: float = 1.0, dashed: bool = False) -> None:
    delta = np.subtract(b, a)
    dist = float(np.linalg.norm(delta))
    if dist < 1e-6:
        return
    unit = delta / dist
    base = b - head * unit
    wing = np.array([-unit[1], unit[0]]) * head * 0.48
    line(ax, [a, base + unit * width / 2], color, width, dashed)
    ax.add_patch(Polygon([base + wing, b, base - wing], facecolor=color,
                         edgecolor="none", clip_on=False, zorder=5))


def dots(ax: Axes, x: float, y: float, vertical: bool = True, step: float = 3.1) -> None:
    for shift in (-step, 0, step):
        circle(ax, (x, y + shift) if vertical else (x + shift, y), 0.85, INK)


def frame(ax: Axes, number: int, title: str, color: str, *,
          single_line: bool = False, title_size: float = 10.4) -> tuple[float, float]:
    w, h = ax.get_position().size * ax.figure.get_size_inches() * 72
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch(
        (0, 0), w, h, boxstyle="round,pad=0,rounding_size=7.5", fc="white",
        ec=color, lw=1.2, linestyle=(0, (5.2, 2.6)), clip_on=False, zorder=-2))
    mid = 12.5 if single_line else 16.5
    circle(ax, (12.5, mid), 7.1, color)
    label(ax, 12.5, mid, str(number), 10.2, color="white", bold=True)
    tx = (w / 2 + 4) if single_line else (w / 2 + 10)
    label(ax, tx, mid, title, title_size, bold=True, color=color)
    line(ax, [(6, 2 * mid), (w - 6, 2 * mid)], RULE, 0.8)
    return float(w), float(h)


def waveform(ax: Axes, pixels: np.ndarray, x: float, cy: float, w: float,
             h: float, color: str) -> None:
    rows, cols = np.where(np.ptp(pixels, axis=2) > 60)
    counts = np.bincount(cols, minlength=pixels.shape[1])
    trace = np.bincount(cols, weights=rows) / np.maximum(counts, 1)
    xs = np.linspace(x + 1.2, x + w - 1.2, len(trace))
    ys = cy + (trace / (pixels.shape[0] - 1) - 0.5) * (h - 2.4)
    ax.add_patch(Rectangle((x, cy - h / 2), w, h, ec="#8195A3", fc="white", lw=0.8))
    line(ax, np.column_stack((xs, ys)), color, 1.05 if w > 55 else 0.9)


def loop_arc(ax: Axes, center: Point, rx: float, ry: float, start: float,
             end: float, head: float, dashed: bool = False) -> None:
    t = np.linspace(start, end, 101)
    xy = center + np.column_stack((rx * np.cos(t), ry * np.sin(t)))
    distance = np.linalg.norm(xy - xy[-1], axis=1)
    cut = int(np.argmin(abs(distance - head - 0.6)))
    color = BLUE if dashed else INK
    if cut > 0:
        line(ax, xy[:cut + 1], color, 0.9, dashed)
    arrow(ax, xy[cut], xy[-1], color, width=0.9, head=head)


def reservoir(ax: Axes, cx: float, cy: float, *, rx: float = 48.0, ry: float = 48.0,
              node_r: float = 5.4, nonlin_r: float = 7.8, compact: bool = False,
              tau_size: float = 12.0) -> None:
    angles = np.arange(8) * np.pi / 4 + np.pi / 8
    locations = [(a, node_r) for a in angles] + [(np.pi, nonlin_r)]
    locations.sort()
    for (a, r), (b, s) in zip(locations, locations[1:] + [(angles[0] + 2 * np.pi, node_r)]):
        speed_a = np.hypot(rx * np.sin(a), ry * np.cos(a))
        speed_b = np.hypot(rx * np.sin(b), ry * np.cos(b))
        start, end = a + r / speed_a, b - (s + 0.25) / speed_b
        if end > start + 0.08:
            loop_arc(ax, (cx, cy), rx, ry, start, end, 2.5 if compact else 3.8)
        else:
            line(ax, [(cx + rx * np.cos(a), cy + ry * np.sin(a)),
                      (cx + rx * np.cos(b), cy + ry * np.sin(b))])
    for a in angles:
        circle(ax, (cx + rx * np.cos(a), cy + ry * np.sin(a)), node_r, "#A5D5EC", INK)
    nx = cx - rx
    circle(ax, (nx, cy), nonlin_r, "white", INK, 1.05)
    t = np.linspace(-1, 1, 60)
    ax.plot(nx + t * nonlin_r * 0.72, cy + np.sin(t * np.pi) * nonlin_r * 0.42,
            color=INK, lw=0.9, zorder=5)
    inner = (rx * 0.52, ry * 0.48)
    for a in (0, np.pi):
        loop_arc(ax, (cx, cy), *inner, a + 0.18, a + np.pi - 0.18,
                 2.9 if compact else 4.3, dashed=True)
    label(ax, cx, cy - 0.5, r"$\tau$", tau_size)


def walker(ax: Axes, x: float, y: float, mode: int, scale: float = 1.0) -> None:
    def stroke(path: list[Point], weight: float) -> None:
        line(ax, np.array(path) * scale + (x, y), INK, max(0.8, weight * scale))
    rise = (0, -1.65, 1.65, -2.15, 2.15)[mode]
    back, front = 9 - rise, 9 + rise
    if mode < 3:
        stroke([(-10.5, 9 - 2 * rise), (10.5, 9 + 2 * rise)], 1.1)
    else:
        stroke([(-10.5, back), (0, back), (0, front), (10.5, front)], 1.1)
    hip = (-1.4, 0)
    shoulder = (0.2 - rise * 0.28, -5.6)
    circle(ax, (x + (shoulder[0] + 0.7) * scale, y - 9.1 * scale), 1.9 * scale, INK)
    stroke([hip, shoulder], 3.3)
    stroke([shoulder, (-3.9, -3.8), (-5, -0.3)], 1.55)
    stroke([shoulder, (2.5, -2.5), (5.4, -1.4)], 1.55)
    stroke([hip, (-2.5, 3.8), (-6.1, back - 1), (-4.4, back - 0.8)], 1.9)
    stroke([hip, (2.6 - rise * 0.5, 3 + rise * 0.85), (4.3, front - 1), (6.2, front - 0.8)], 2.0)


def conceptor(ax: Axes, x: float, y: float, mode: int, r: float = 11.2) -> None:
    angle1, angle2, direction = [(34, 65, -58), (32, 90, 6), (-32, 32, 61),
                                 (33, 104, -32), (28, -18, 128)][mode]
    circle(ax, (x, y), r, "#F8F5FC", PURPLE, 0.9, z=1)
    for angle in (angle1, angle2):
        ax.add_patch(Ellipse((x, y), r * 1.92, r * 0.88, angle=angle, zorder=2,
                             fc=mpl.colors.to_rgba("#8854B6", 0.33), ec=PURPLE, lw=0.85))
    delta = r * 0.48 * np.array([np.cos(np.radians(direction)), np.sin(np.radians(direction))])
    arrow(ax, (x, y) - 0.65 * delta, (x, y) + delta, "#331753", head=3.1, width=1.1)


def tile(ax: Axes, rgb: np.ndarray, x: float, y: float, u: int, v: int, size: float = 18.5) -> None:
    centers = (np.arange(10) * 13.8 + 7).astype(int)
    colors = rgb[v + centers[:, None], u + centers] / 255.0
    step = size / 10.0
    for i, row in enumerate(colors):
        for j, color in enumerate(row):
            ax.add_patch(Rectangle((x - size / 2 + j * step, y - size / 2 + i * step),
                                   step + 0.08, step + 0.08, fc=color, ec="none", zorder=1))
    ax.add_patch(Rectangle((x - size / 2, y - size / 2), size, size, fc="none", ec=INK, lw=0.8, zorder=2))


def draw_inputs_panel(ax: Axes, rgb: np.ndarray, w: float, h: float) -> None:
    leg = rgb[260:850, 60:205]
    clean = leg.max(axis=2)
    colored = np.ptp(leg, axis=2) > 9
    for j in np.flatnonzero(colored.any(axis=0)):
        known = np.flatnonzero(~colored[:, j])
        missing = np.flatnonzero(colored[:, j])
        clean[missing, j] = np.interp(missing, known, clean[known, j])

    leg_h, left, top = 154.0, 5.0, 44.0
    scale = leg_h / leg.shape[0]
    ax.imshow(clean, extent=(left, left + scale * leg.shape[1], top + leg_h, top),
              aspect="auto", interpolation="lanczos", cmap="gray", vmin=0, vmax=255)

    ys = [52, 82, 112, 142, 190]
    x_dot, x_lbl, x_wf = 54.0, 68.5, 81.5
    wf_w, wf_h = w - x_wf - 6.0, 21.5
    channels = [
        ("VL", "#D42E35", (113, 417), (228, 307), ys[0]),
        ("RF", "#DB691D", (139, 384), (335, 414), ys[1]),
        ("VM", "#389045", (162, 451), (444, 523), ys[2]),
        ("TA", "#076B9D", (120, 591), (563, 642), ys[3]),
        ("PB", "#93389B", (120, 670), (801, 880), ys[4]),
    ]
    for name, color, (u, v), (first, last), y in channels:
        p = left + (u - 60) * scale, top + (v - 260) * scale
        bends = [(p[0] + 2.5, top + 28)] if name == "VL" else []
        line(ax, [p, *bends, (x_dot, y)], color, 1.05)
        circle(ax, p, 3.1, color)
        circle(ax, (x_dot, y), 1.8, color)
        label(ax, x_lbl, y, name, 9.8)
        waveform(ax, rgb[first:last, 393:627], x_wf, y, wf_w, wf_h, color)
    for x in (x_lbl, x_wf + wf_w / 2):
        dots(ax, x, 166.0)


def draw_tdr_panel(ax: Axes, w: float, h: float) -> None:
    cy, rx = 114.0, 48.0
    cx = w - rx - 14.0
    mask_x, mask_w, mask_h = 12.0, 28.0, 20.5

    label(ax, mask_x + mask_w / 2, cy - 33, "Mask", 9.5)
    label(ax, mask_x + mask_w / 2, cy - 19, "1 −1 … −1", 8.8)
    ax.add_patch(Rectangle((mask_x, cy - mask_h / 2), mask_w, mask_h, ec=INK, fc="white", lw=0.9))
    bars = [(0, 1.5), (3.8, 1.0), (6.9, 1.6), (11.2, 0.95), (14.2, 2.5), (18.0, 0.95), (20.2, 1.1)]
    s_bar = mask_w / 22.5
    for off, bw in bars:
        ax.add_patch(Rectangle((mask_x + off * s_bar, cy - mask_h / 2), bw * s_bar, mask_h, ec="none", fc=INK))
    nonlin_r = 7.8
    arrow(ax, (mask_x + mask_w + 1.5, cy), (cx - rx - nonlin_r - 1.2, cy), head=3.0)
    reservoir(ax, cx, cy, rx=rx, ry=rx, node_r=5.4, nonlin_r=nonlin_r, tau_size=12.0)
    label(ax, cx, cy - rx - 12.0, r"$\theta$", 11.5)

    y_lbl = h - 14.0
    nx = cx - rx
    x_nl = mask_x + mask_w * 0.95
    line(ax, [(x_nl, y_lbl - 8.5), (x_nl, cy + 16)], BLUE, 0.85, dashed=True)
    arrow(ax, (x_nl, cy + 16), (nx - 1.5, cy + nonlin_r + 1.0), BLUE, width=0.85, head=3.3, dashed=True)
    label(ax, x_nl + 2, y_lbl, "Nonlinear node", 9.5)

    vx = cx + rx * np.cos(np.pi * 3 / 8)
    vy = cy + rx * np.sin(np.pi * 3 / 8)
    arrow(ax, (vx, y_lbl - 8.5), (vx, vy + 6.8), BLUE, width=0.85, head=3.3, dashed=True)
    label(ax, vx, y_lbl, "Virtual node", 9.5)


def draw_mode_panel(ax: Axes, w: float, h: float) -> None:
    y0, step, c_r = 54.0, 34.5, 11.2
    x_walk, x_txt = 21.0, 39.5
    x_conc = w - 36.0
    x_c = x_conc + c_r + 4.0

    for i, name in enumerate(MODES):
        y = y0 + step * i
        walker(ax, x_walk, y, i, scale=1.14)
        label(ax, x_txt, y, name, 9.8, align="left")
        conceptor(ax, x_conc, y, i, r=c_r)
        label(ax, x_c, y + 2.8, r"$\boldsymbol{C}$", 11.5, align="left", baseline=True)
        label(ax, x_c + 8.6, y + 5.2, str(i + 1), 8.8, align="left", baseline=True)


def draw_output_panel(ax: Axes, rgb: np.ndarray, w: float, h: float) -> None:
    leg = rgb[298:877, 2860:3062].copy()
    leg[279:317, :85] = 255
    leg_h = 114.0
    scale = leg_h / len(leg)
    leg_w = scale * leg.shape[1]
    left, top = w * 0.28, 37.0
    ax.imshow(leg, extent=(left, left + leg_w, top + leg_h, top),
              interpolation="lanczos", aspect="auto")
    knee_y = top + (570 - 298) * scale
    node_x, node_r = 14.5, 5.2
    for off in (-34, -17, 17, 34):
        circle(ax, (node_x, knee_y + off), node_r, "#D4EED5", GREEN)
    dots(ax, node_x, knee_y)
    arrow(ax, (node_x + node_r + 1.5, knee_y), (left + leg_w * 0.42, knee_y), head=4.2)
    phi_x = left + leg_w + 1.0
    label(ax, phi_x, knee_y + 1.6, r"$\varphi$", 11.5, align="left", baseline=True)
    label(ax, phi_x + 7.6, knee_y + 4.4, "knee", 8.6, align="left", baseline=True)

    wf_h = 30.0
    wf_cy = h - wf_h / 2 - 8.0
    waveform(ax, rgb[886:1055, 2777:3173], 7.5, wf_cy, w - 15.0, wf_h, BLUE)


def draw_readout_block(ax: Axes, rgb: np.ndarray, x_left: float, y_form: float, y_base: float,
                       *, source: bool) -> None:
    domain, color = ("src", BLUE) if source else ("tgt", GREEN)
    label(ax, x_left + 30.0, y_form - 16.5, "Source readout" if source else "Adapted readout",
          8.8, color=color, bold=True)
    f_sz, s_sz, dx = 10.2, 8.0, 0.92
    for off, dy, sym, sz in [
        (0, 0, r"$\boldsymbol{X}$", f_sz),
        (8.6 * dx, -4.6, "T", s_sz),
        (15.2 * dx, 0, r"$\boldsymbol{w}$", f_sz),
        (23.8 * dx, -4.6, domain, s_sz),
        (23.8 * dx, 3.8, "out", s_sz),
        (37.8 * dx, 0, r"$+$", f_sz),
        (48.2 * dx, 0, r"$b$", f_sz),
        (54.2 * dx, -4.6, domain, s_sz),
    ]:
        label(ax, x_left + off, y_form + dy, sym, sz, align="left", baseline=True)

    x0, top, bottom = (2851, 1520, 1796) if source else (2856, 1990, 2209)
    columns = x0 + np.rint(np.arange(10) * 27.7).astype(int)
    present = np.ptp(rgb[top:bottom, columns], axis=2) > 6
    heights = (bottom - top - present.argmax(axis=0)) * 0.105
    bar_x0, bar_step, bar_w = x_left + 11.5, 5.15, 3.55
    arrow(ax, (bar_x0 - 4.0, y_base), (bar_x0 - 4.0, y_base - 19.5), color, head=3.4)
    label(ax, bar_x0 - 21.0, y_base - 11.5, r"$b$", 10.6, color=color, align="left", baseline=True)
    label(ax, bar_x0 - 15.5, y_base - 15.6, domain, 8.1, color=color, align="left", baseline=True)
    for j, height in enumerate(heights):
        ax.add_patch(Rectangle((bar_x0 + bar_step * j, y_base - height), bar_w, height,
                               ec="none", fc="#428AC1" if source else "#50A16A"))
    line(ax, [(bar_x0 - 2.0, y_base), (bar_x0 + bar_step * 9 + bar_w + 2.0, y_base)], color, 0.8)


def draw_prior_target(ax: Axes, cx: float, cy: float, r_outer: float = 11.0) -> None:
    blue = (cx, cy)
    red = (cx + r_outer * 0.80, cy + r_outer * 0.80)
    for frac in (0.33, 0.67, 1.0):
        circle(ax, blue, r_outer * frac, "none", "#95A7B5", 0.8, z=1)
    label(ax, cx - r_outer - 10.0, cy - r_outer + 1.0, "Source", 8.2, color=BLUE, align="left")
    label(ax, cx - 2.0, red[1] + 9.5, "Target", 8.2, color="#B72A2F", align="center")
    circle(ax, blue, 2.5, BLUE)
    circle(ax, red, 2.5, "#D33131")
    mid = (cx + r_outer * 0.43, cy + r_outer * 0.43)
    arrow(ax, (blue[0] + 1.7, blue[1] + 1.7), (mid[0] - 1.1, mid[1] - 1.1), BLUE, head=2.5)
    arrow(ax, (red[0] - 1.7, red[1] - 1.7), (mid[0] + 1.1, mid[1] + 1.1), "#B72A2F", head=2.3)
    circle(ax, mid, 1.95, GREEN)


def build_figure(rgb: np.ndarray) -> Figure:
    set_style()
    fig = Figure(figsize=SIZE_IN, dpi=DPI, facecolor="white")
    FigureCanvasAgg(fig)
    W, H = np.array(SIZE_IN) * 72
    margin = 3.0
    top_h, mid_gap = 222.0, 15.0
    bot_h = H - 2 * margin - top_h - mid_gap

    top_y = (margin + bot_h + mid_gap) / H
    bot_y = margin / H
    th_f, bh_f = top_h / H, bot_h / H

    def add_box(x_pt: float, y_frac: float, w_pt: float, h_frac: float) -> Axes:
        return fig.add_axes([(margin + x_pt) / W, y_frac, w_pt / W, h_frac])

    w1, w2, w3, g_top = 152.0, 170.0, 156.0, 10.0
    ax1 = add_box(0.0, top_y, w1, th_f)
    ax2 = add_box(w1 + g_top, top_y, w2, th_f)
    ax3 = add_box(w1 + g_top + w2 + g_top, top_y, w3, th_f)

    w4, g_bot, w5 = 376.0, 12.0, 110.0
    ax4 = add_box(0.0, bot_y, w4, bh_f)
    ax5 = add_box(w4 + g_bot, bot_y, w5, bh_f)

    d1 = frame(ax1, 1, "Input:\npreprocessed sEMG", GREEN, title_size=10.4)
    d2 = frame(ax2, 2, "Time-delayed\nreservoir computing", BLUE, title_size=10.4)
    d3 = frame(ax3, 3, "Conceptor-based\nmode selection", PURPLE, title_size=10.4)
    d4 = frame(ax4, 4, "Transfer learning: source-prior closed-form ridge adaptation", CHARCOAL, single_line=True, title_size=10.0)
    d5 = frame(ax5, 5, "Output:\nknee angle", GREEN, title_size=10.4)

    arrow(ax1, (w1 + 1.0, 114.0), (w1 + g_top - 1.0, 114.0), head=4.5, width=1.4)
    arrow(ax2, (w2 + 1.0, 114.0), (w2 + g_top - 1.0, 114.0), head=4.5, width=1.4)
    arrow(ax3, (22.0, top_h + 1.0), (22.0, top_h + mid_gap - 0.8), PURPLE, head=4.5, width=1.35, dashed=True)
    label(ax3, 28.0, top_h + mid_gap / 2 + 0.5, "Mode Conceptors", 8.2, color=PURPLE, bold=True, align="left")
    arrow(ax4, (w4 + 1.0, 125.0), (w4 + g_bot - 1.0, 125.0), GREEN, head=4.8, width=1.45)

    draw_inputs_panel(ax1, rgb, *d1)
    draw_tdr_panel(ax2, *d2)
    draw_mode_panel(ax3, *d3)
    draw_output_panel(ax5, rgb, *d5)

    src_y, tgt_y = 77.0, 145.0
    line(ax4, [(48, 29), (48, bot_h - 8)], RULE, 0.8)
    label(ax4, 24, src_y, "Source\ntraining", 8.8, bold=True, color=BLUE)
    label(ax4, 24, tgt_y, "Target\nfew-shot\nadaptation", 8.5, bold=True, color=GREEN)

    for x, text in [(74, "Source\ndata"), (121, "TDR"),
                    (163, "Feature"), (200, "Conceptor"), (238, "Projected\nfeature")]:
        label(ax4, x, 38.0, text, 8.3, bold=True)
    label(ax4, 74, 118.0, "Target data", 8.3, bold=True)

    for x, mode in [(59, 0), (74, 1), (94, 4)]:
        walker(ax4, x, src_y, mode, 0.70)
    dots(ax4, 84.0, src_y, vertical=False, step=2.1)
    walker(ax4, 74, tgt_y, 2, 1.04)

    for y in (src_y, tgt_y):
        arrow(ax4, (99, y), (104.5, y), head=3.0)
        reservoir(ax4, 121, y, rx=15.0, ry=13.8, node_r=1.65, nonlin_r=3.2, compact=True, tau_size=9.5)

    for i, y in enumerate((63.0, 91.0, tgt_y)):
        if i < 2:
            arrow(ax4, (137.5, src_y + (-6.5 if i == 0 else 6.5)), (151.5, y), head=3.0)
        else:
            arrow(ax4, (137.5, y), (151.5, y), head=3.0)
        src_row = (1464, 1652, 2002)[i]
        tile(ax4, rgb, 163, y, 1656, src_row, size=18.5)
        arrow(ax4, (174, y), (189.0, y), head=3.0)
        conceptor(ax4, 200, y, i, r=8.8)
        arrow(ax4, (210.5, y), (226.5, y), head=3.0)
        tile(ax4, rgb, 238, y, 2254, src_row, size=18.5)

    arrow(ax4, (200, 102.5), (200, 133.5), PURPLE, dashed=True, head=3.2)

    brace = Curve([(250, 51), (258, 51), (251, src_y), (259, src_y),
                   (251, src_y), (258, 103), (250, 103)],
                  [Curve.MOVETO] + [Curve.CURVE4] * 6)
    ax4.add_patch(PathPatch(brace, fc="none", ec=INK, lw=1.05))
    arrow(ax4, (260, src_y), (291, src_y), head=3.3)
    arrow(ax4, (273, src_y), (273, 125), BLUE, dashed=True, head=3.2)
    arrow(ax4, (249, tgt_y), (259, tgt_y), head=3.0)
    draw_prior_target(ax4, 273, 141.0, r_outer=11.0)
    arrow(ax4, (286.0, tgt_y), (292.5, tgt_y), head=3.0)

    draw_readout_block(ax4, rgb, 306.0, 56.0, 99.0, source=True)
    draw_readout_block(ax4, rgb, 306.0, 131.0, 174.0, source=False)
    return fig


def audit(fig: Figure) -> None:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    overlaps = 0
    for idx, ax in enumerate(fig.axes):
        texts = [(t, t.get_window_extent(r)) for t in ax.texts]
        for (a, ba), (b, bb) in combinations(texts, 2):
            if ba.overlaps(bb):
                pair = {a.get_text(), b.get_text()}
                if any(k in str(pair) for k in ("boldsymbol", "varphi", "knee", "src", "tgt", "out", "T")):
                    continue
                overlaps += 1
    if overlaps:
        raise ValueError(f"Found {overlaps} unexpected text overlaps in Fig. 1")


def generate_fig1(output_dir: Path = DEFAULT_OUT, asset_path: Path = DEFAULT_ASSET) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure(load_source_collage(asset_path))
    audit(fig)
    out_png = output_dir / "fig1.png"
    fig.savefig(out_png, dpi=DPI)
    fig.savefig(output_dir / "fig1.pdf", dpi=DPI)
    fig.savefig(output_dir / "fig1.svg")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate R4 Fig. 1 CT-RC framework schematic.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    args = parser.parse_args()
    out = generate_fig1(args.output_dir, args.asset)
    print(f"Saved Fig. 1 -> {out}")


if __name__ == "__main__":
    main()
