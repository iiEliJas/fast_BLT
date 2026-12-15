"""SimpleWiki-30M training curves.

Reads ``eval_curve.csv`` and ``train_monitor.csv`` from
``docs/experiments/data/E012_simplewiki_30m`` and writes:

    graphs/simplewiki_30m_quality.png        held-out BPB + masked accuracy
    graphs/simplewiki_30m_train_vs_heldout.png  train-side vs held-out BPB

The early loss spike (steps 25k-45k) falls above the plotted window. Those
points are not discarded: they are clamped to the top edge of the axis and
drawn as upward triangles (open for held-out, filled for train-side), with the
peak labelled on the figure. The raw series is plotted unsmoothed so the spike
and the generalisation gap stay visible.

Requires matplotlib, declared as the project's ``plots`` extra
(matplotlib, numpy). In this repo the plotting environment is::

    uv pip install --python pysrc/.venv/bin/python matplotlib

or, with pip::

    pip install ".[plots]"

Usage::

    pysrc/.venv/bin/python fblt/scripts/simplewiki_plots.py
    pysrc/.venv/bin/python fblt/scripts/simplewiki_plots.py --data ... --out graphs
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HELDOUT_COLOR = "#4477aa"
TRAIN_COLOR = "#ee6677"
ACC_COLOR = "#44aa77"
GRID_ALPHA = 0.25
Y_MIN = 3.1
Y_MAX = 5.0
QUALITY_Y_MIN = 3.12
QUALITY_Y_MAX = 5.05
SESSION_ENDS = [87400, 170800, 254200, 299200, 382600, 466000]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="docs/experiments/data/E012_simplewiki_30m")
    p.add_argument("--out", default="graphs")
    return p.parse_args(argv)


def load_csv(path):
    if not os.path.exists(path):
        raise SystemExit(f"missing input CSV: {path}")
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def style_steps(ax):
    ax.set_xlim(0, 500000)
    ax.set_xticks(range(0, 500001, 100000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{x / 1000:.0f}k" if x else "0"))
    ax.set_xlabel("Training steps")
    ax.grid(alpha=GRID_ALPHA)


def split_clipped(series):
    points = list(series)
    visible = [(s, v) for s, v in points if v <= Y_MAX]
    clipped = [(s, v) for s, v in points if v > Y_MAX]
    return visible, clipped


def draw_clipped(ax, clipped, color, y=Y_MAX, filled=False):
    if not clipped:
        return
    ax.plot(
        [s for s, _ in clipped],
        [y] * len(clipped),
        linestyle="none",
        marker="^",
        markersize=6,
        markerfacecolor=color if filled else "none",
        markeredgecolor=color,
        markeredgewidth=1.0,
        clip_on=False,
        zorder=5,
    )


def annotate_spike(ax, text, peak_step, text_xy):
    ax.annotate(
        text,
        xy=(peak_step, Y_MAX),
        xytext=text_xy,
        fontsize=7.5,
        color="#444444",
        ha="left",
        va="top",
        arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.7},
    )


def plot_quality(eval_rows, out_dir):
    steps = [int(r["step"]) for r in eval_rows]
    bpb = [float(r["causal_bpb"]) for r in eval_rows]
    acc = [float(r["masked_acc"]) for r in eval_rows]

    fig, ax1 = plt.subplots(figsize=(8.5, 5.5))
    ax1.plot(steps, bpb, color=HELDOUT_COLOR, lw=1.2, zorder=2, label="held-out causal BPB")
    ax1.plot(
        steps,
        bpb,
        linestyle="none",
        marker="o",
        markersize=2.6,
        markerfacecolor="white",
        markeredgecolor=HELDOUT_COLOR,
        markeredgewidth=0.7,
        zorder=3,
    )

    _, clipped = split_clipped(zip(steps, bpb))
    draw_clipped(ax1, clipped, HELDOUT_COLOR, y=QUALITY_Y_MAX)
    peak_step, peak_val = max(clipped, key=lambda p: p[1])
    first_step, first_val = clipped[0]
    note = (
        "early spike clipped\n"
        f"{first_step / 1000:.0f}k {first_val:.2f}, peak {peak_val:.2f} @ "
        f"{peak_step / 1000:.0f}k\n(up triangles at axis top)"
    )
    ax1.text(
        5000,
        3.44,
        note,
        fontsize=7.5,
        color="#444444",
        ha="left",
        va="top",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc"},
    )

    # Faint session-end markers; kept unlabelled so they read as context only.
    for x in SESSION_ENDS:
        ax1.axvline(x, color="gray", lw=0.6, ls="--", alpha=0.18, zorder=0)

    final_step, final_val = steps[-1], bpb[-1]
    ax1.annotate(
        f"{final_val:.4f}",
        xy=(final_step, final_val),
        xytext=(-8, 9),
        textcoords="offset points",
        fontsize=8,
        color=HELDOUT_COLOR,
        ha="right",
    )

    ax1.set_ylim(QUALITY_Y_MIN, QUALITY_Y_MAX)
    ax1.set_ylabel("held-out causal bits per byte")
    style_steps(ax1)

    ax2 = ax1.twinx()
    ax2.plot(steps, acc, color=ACC_COLOR, lw=1.2, zorder=2, label="masked accuracy")
    ax2.plot(
        steps,
        acc,
        linestyle="none",
        marker="s",
        markersize=2.2,
        markerfacecolor="white",
        markeredgecolor=ACC_COLOR,
        markeredgewidth=0.6,
        zorder=3,
    )
    ax2.set_ylim(0.0, 0.40)
    ax2.set_ylabel("masked accuracy", color=ACC_COLOR)
    ax2.tick_params(axis="y", colors=ACC_COLOR)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right", framealpha=0.9)

    fig.tight_layout()
    path = os.path.join(out_dir, "simplewiki_30m_quality.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def plot_train_vs_heldout(eval_rows, train_rows, out_dir):
    held_steps = [int(r["step"]) for r in eval_rows]
    held = [float(r["causal_bpb"]) for r in eval_rows]
    train_steps = [int(r["step"]) for r in train_rows]
    train = [float(r["bpb_train"]) for r in train_rows]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(train_steps, train, color=TRAIN_COLOR, lw=1.2, zorder=2, label="train-side BPB")
    ax.plot(
        train_steps,
        train,
        linestyle="none",
        marker="s",
        markersize=2.6,
        markerfacecolor="white",
        markeredgecolor=TRAIN_COLOR,
        markeredgewidth=0.7,
        zorder=3,
    )
    ax.plot(held_steps, held, color=HELDOUT_COLOR, lw=1.2, zorder=2, label="held-out causal BPB")
    ax.plot(
        held_steps,
        held,
        linestyle="none",
        marker="o",
        markersize=2.6,
        markerfacecolor="white",
        markeredgecolor=HELDOUT_COLOR,
        markeredgewidth=0.7,
        zorder=3,
    )

    _, train_clipped = split_clipped(zip(train_steps, train))
    _, held_clipped = split_clipped(zip(held_steps, held))
    draw_clipped(ax, train_clipped, TRAIN_COLOR, filled=True)
    draw_clipped(ax, held_clipped, HELDOUT_COLOR, y=Y_MAX - 0.06)

    peak_train_step, peak_train = max(train_clipped, key=lambda p: p[1])
    _, peak_held = max(held_clipped, key=lambda p: p[1])
    spec = (
        "early spike clipped:\n"
        f"train peak {peak_train:.2f}, held-out peak {peak_held:.2f} @ "
        f"{peak_train_step / 1000:.0f}k"
    )
    annotate_spike(ax, spec, peak_train_step, text_xy=(60000, Y_MAX - 0.04))

    ax.annotate(
        f"{held[-1]:.4f}",
        xy=(held_steps[-1], held[-1]),
        xytext=(-8, 9),
        textcoords="offset points",
        fontsize=8,
        color=HELDOUT_COLOR,
        ha="right",
    )
    ax.annotate(
        f"{train[-1]:.3f}",
        xy=(train_steps[-1], train[-1]),
        xytext=(-8, 9),
        textcoords="offset points",
        fontsize=8,
        color=TRAIN_COLOR,
        ha="right",
    )

    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_ylabel("causal bits per byte")
    style_steps(ax)
    ax.legend(fontsize=8, loc="lower left", framealpha=0.9)

    fig.tight_layout()
    path = os.path.join(out_dir, "simplewiki_30m_train_vs_heldout.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    eval_rows = load_csv(os.path.join(args.data, "eval_curve.csv"))
    train_rows = load_csv(os.path.join(args.data, "train_monitor.csv"))
    plot_quality(eval_rows, args.out)
    plot_train_vs_heldout(eval_rows, train_rows, args.out)
    print(f"done — figures in {args.out}/")


if __name__ == "__main__":
    main()
