"""Reproduce R4 Figure 5: Continuous level-walking to slope-descent transition on Camargo Subject 6."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NPZ = REPO_ROOT / "artifacts" / "camargo" / "predictions_r3.npz"
DEFAULT_OUT = REPO_ROOT / "outputs" / "figures"

SAMPLE_RATE = 200.0
WINDOW = 20  # +-20 samples = +-0.10 s at 200 Hz


def draw_walker_icon(ax, foot_x: float, foot_y: float, height_ax: float = 0.21, slope_deg: float = 0.0) -> None:
    fig = ax.figure
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    aspect = bbox.height / bbox.width

    disp_pt = ax.transData.transform((foot_x, foot_y))
    x0, y0 = ax.transAxes.inverted().transform(disp_pt)
    lean = -0.06 if slope_deg < 0 else 0.02
    s = height_ax

    def to_ax(u: float, v: float) -> tuple[float, float]:
        return (x0 + u * s * aspect, y0 + v * s)

    hip = (0.02 + lean * 0.2, 0.44)
    shoulder = (0.05 + lean * 0.8, 0.76)
    head_c = (0.08 + lean * 1.1, 0.90)

    if slope_deg >= 0:
        l_knee, l_foot = (-0.10, 0.22), (-0.18, 0.01)
        r_knee, r_foot = (0.14, 0.24), (0.17, 0.01)
        l_elbow, l_hand = (-0.09, 0.59), (-0.16, 0.44)
        r_elbow, r_hand = (0.17, 0.60), (0.21, 0.46)
    else:
        l_knee, l_foot = (-0.08, 0.27), (-0.17, 0.07)
        r_knee, r_foot = (0.12, 0.20), (0.14, -0.05)
        l_elbow, l_hand = (-0.08, 0.61), (-0.15, 0.47)
        r_elbow, r_hand = (0.16, 0.59), (0.19, 0.44)

    tr = ax.transAxes
    lw_torso, lw_limb = 3.2, 2.0

    def seg(p1, p2, lw, z=6):
        q1, q2 = to_ax(*p1), to_ax(*p2)
        ax.plot([q1[0], q2[0]], [q1[1], q2[1]], transform=tr, color="#111111",
                linewidth=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z)

    seg(hip, shoulder, lw_torso, z=6)
    seg(hip, l_knee, lw_limb, z=5)
    seg(l_knee, l_foot, lw_limb, z=5)
    seg(shoulder, l_elbow, lw_limb * 0.88, z=5)
    seg(l_elbow, l_hand, lw_limb * 0.88, z=5)
    seg(hip, r_knee, lw_limb, z=7)
    seg(r_knee, r_foot, lw_limb, z=7)
    seg(shoulder, r_elbow, lw_limb * 0.88, z=7)
    seg(r_elbow, r_hand, lw_limb * 0.88, z=7)

    hc = to_ax(*head_c)
    r_v = 0.092 * s
    ax.add_patch(mpatches.Ellipse(hc, width=2.0 * r_v * aspect, height=2.0 * r_v,
                                  facecolor="#111111", edgecolor="none", transform=tr, zorder=8))


def generate_fig5(pred_npz: Path = DEFAULT_NPZ, out_dir: Path = DEFAULT_OUT) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(pred_npz)
    y_true = data["y_true"].reshape(-1)
    y_tdr = data["y_pred_tdr"].reshape(-1)
    y_ctrc = data["y_pred_ctrc"].reshape(-1)
    y_lstm = data["y_pred_lstm_ft"].reshape(-1)
    switch = int(data["switch_indices"][1])

    lo, hi = switch - WINDOW, switch + WINDOW
    x = (np.arange(lo, hi) - switch) / SAMPLE_RATE

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.edgecolor": "black",
            "axes.linewidth": 1.15,
            "axes.labelsize": 14.5,
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "legend.fontsize": 13.0,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    series = [
        ("Measured", y_true, "#9e9e9e", "o", 46),
        ("TDR", y_tdr, "#7f7f7f", "x", 38),
        ("CT-RC", y_ctrc, "#4f81bd", "s", 34),
        ("LSTM-FT", y_lstm, "#d6605b", "^", 38),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 4.15), dpi=450)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.84, bottom=0.165)

    x_left = x[0] - 0.5 / SAMPLE_RATE
    x_right = x[-1] + 0.5 / SAMPLE_RATE
    ax.axvspan(x_left, 0.0, color="#e8f3ff", alpha=0.85, lw=0, zorder=0)
    ax.axvspan(0.0, x_right, color="#fff0e6", alpha=0.85, lw=0, zorder=0)
    ax.axvline(0.0, color="black", linewidth=1.15, linestyle="--", zorder=2)

    pre_mask = x < 0.0
    post_mask = x >= 0.0
    for label, values, color, marker, size in series:
        y_win = values[lo:hi]
        ax.plot(x[pre_mask], y_win[pre_mask], color=color, linewidth=0.95, linestyle="--", alpha=0.75, zorder=3)
        ax.plot(x[post_mask], y_win[post_mask], color=color, linewidth=0.95, linestyle="--", alpha=0.75, zorder=3)
        kwargs = {"label": label, "color": color, "marker": marker, "s": size, "alpha": 0.94, "linewidths": 1.15, "zorder": 4}
        if marker != "x":
            kwargs["edgecolors"] = "none" if marker == "o" else color
        ax.scatter(x, y_win, **kwargs)

    ax.set_xlabel("Time relative to transition (s)", labelpad=9)
    ax.set_ylabel("Normalized knee angle", labelpad=8)
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(0.125, 0.665)
    ax.set_xticks([-0.100, -0.075, -0.050, -0.025, 0.000, 0.025, 0.050, 0.075])
    ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6])
    ax.grid(True, color="#b0b0b0", alpha=0.45, linewidth=0.75)
    ax.set_axisbelow(True)

    leg = ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.045), ncol=4, frameon=True, fancybox=False,
        edgecolor="black", framealpha=1.0, handletextpad=0.35, columnspacing=1.55, borderpad=0.42,
    )
    leg.get_frame().set_linewidth(1.0)

    ax.annotate(
        "Transition time", xy=(0.0008, 0.515), xytext=(0.0155, 0.515),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.25, mutation_scale=13),
        fontsize=14.0, va="center", ha="left", zorder=6,
    )

    ax.plot([-0.030, 0.000, 0.024], [0.175, 0.175, 0.132], color="black", linewidth=1.45, solid_capstyle="round", zorder=5)
    draw_walker_icon(ax, foot_x=-0.0085, foot_y=0.176, height_ax=0.170, slope_deg=0.0)
    draw_walker_icon(ax, foot_x=0.0125, foot_y=0.152, height_ax=0.170, slope_deg=-18.0)

    for spine in ax.spines.values():
        spine.set_linewidth(1.15)
        spine.set_color("black")

    png_path = out_dir / "fig5.png"
    fig.savefig(png_path, dpi=450, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_dir / "fig5.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce R4 Fig. 5 Camargo continuous transition figure.")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_NPZ)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = generate_fig5(args.predictions, args.output_dir)
    print(f"Saved Fig. 5 -> {out}")


if __name__ == "__main__":
    main()
