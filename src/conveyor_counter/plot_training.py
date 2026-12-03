"""Training curves for experiments A (real) and B (real + synthetic), as small multiples.

Three panels, each with one y-axis (never two scales on one plot):
  1. validation mAP50-95 per epoch, A vs B   -> convergence and which is better
  2. box loss train vs val, experiment A      -> overfitting check
  3. box loss train vs val, experiment B

Caveat on panel 1: B's validation set also contains synthetic images (bags/bottles),
so its val mAP is not directly comparable with A's. The fair comparison is on the
real test set (stage 6); here the curves show convergence, not the winner.

Usage:
    uv run python -m conveyor_counter.plot_training
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from conveyor_counter.paths import FIGURES_DIR, REPORTS_DIR  # noqa: E402

RUNS = {"A: só real": "yolo26n_real", "B: real + sintético": "yolo26n_mixed"}
SERIES = ("#257de0", "#f47230")  # categorical slots 1-2 (validated for CVD)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def load(run: str) -> pd.DataFrame:
    df = pd.read_csv(REPORTS_DIR / "training" / run / "results.csv")
    df.columns = df.columns.str.strip()
    return df


def style(ax: plt.Axes, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel("época", color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def end_label(ax: plt.Axes, x: pd.Series, y: pd.Series, text: str) -> None:
    """Direct label at the line's last point, in text ink (colour is on the line)."""
    ax.annotate(
        text,
        (x.iloc[-1], y.iloc[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=TEXT,
    )


def main() -> None:
    data = {label: load(run) for label, run in RUNS.items()}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)

    ax = axes[0]
    for (label, df), color in zip(data.items(), SERIES, strict=True):
        ax.plot(df["epoch"], df["metrics/mAP50-95(B)"], color=color, linewidth=2, label=label)
        end_label(ax, df["epoch"], df["metrics/mAP50-95(B)"], label.split(":")[0])
    style(ax, "mAP50-95 na validação", "mAP50-95")
    ax.legend(frameon=False, labelcolor=TEXT)

    for ax, (label, df) in zip(axes[1:], data.items(), strict=True):
        for col, color, name in (
            ("train/box_loss", SERIES[0], "treino"),
            ("val/box_loss", SERIES[1], "validação"),
        ):
            ax.plot(df["epoch"], df[col], color=color, linewidth=2, label=name)
            end_label(ax, df["epoch"], df[col], name)
        style(ax, f"Box loss: {label}", "box loss")
        ax.legend(frameon=False, labelcolor=TEXT)

    out = FIGURES_DIR / "training_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
