#!/usr/bin/env python3
"""Plot a configurable roofline model with arbitrary annotated workloads.

Run:
    python roofline.py

Edit PEAK_TFLOPS, MEMORY_TBPS, and POINTS to customize the figure.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


# -------- Hardware configuration --------
DEVICE_NAME = "v5e (torch.float32)"
PEAK_TFLOPS = 202.7
MEMORY_TBPS = 0.8191576
X_LIMITS = (0.001, 1e4)
Y_LIMITS = (0.001, 1.5e6)
OUTPUT_FILE = Path(__file__).with_name("roofline.png")


@dataclass(frozen=True)
class Workload:
    name: str
    intensity: float                 # FLOPs / byte
    performance: float               # achieved GFLOP/s
    offset: tuple[int, int] = (8, 8) # annotation offset in screen points


# Change/add/remove points freely. Each point gets its own label.
POINTS = [
    # Workload("attempt-1", 0.181, 0.0997, (9, -20)),
    Workload("attempt-1", 0.0084, 0.4945, (9, -20)),
    Workload("attempt-2", 0.0084, 0.7723, (9, 20)),
    Workload("attempt-3", 0.1538, 6.0113, (9, -20)),
]



def tensorboard_number(value: float) -> str:
    """Render powers of ten as ordinary decimal values, as in TensorBoard."""
    if value >= 1:
        return f"{value:,.0f}"
    exponent = int(round(np.log10(value)))
    return f"{value:.{-exponent}f}"


def format_tensorboard_axes(ax: plt.Axes, x_limits, y_limits) -> None:
    """Decade ticks, plain numbers, and staggered X-axis labels."""
    x_exponents = range(int(np.ceil(np.log10(x_limits[0]))),
                        int(np.floor(np.log10(x_limits[1]))) + 1)
    y_exponents = range(int(np.ceil(np.log10(y_limits[0]))),
                        int(np.floor(np.log10(y_limits[1]))) + 1)
    xticks = [10.0 ** exp for exp in x_exponents]
    yticks = [10.0 ** exp for exp in y_exponents]
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.yaxis.set_major_locator(FixedLocator(yticks))

    # TensorBoard alternates adjacent decade labels between two rows.
    tick_labels = [f"{tensorboard_number(tick)}\n" if i % 2 == 0
                   else f"\n{tensorboard_number(tick)}"
                   for i, tick in enumerate(xticks)]
    ax.set_xticks(xticks, labels=tick_labels)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: tensorboard_number(value)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="both", which="major", length=0, labelsize=11, pad=6)
    ax.grid(True, which="major", color="#c8c8c8", linewidth=0.9)
    ax.set_axisbelow(True)


def plot_roofline(
    peak_tflops: float,
    memory_tbps: float,
    points: list[Workload],
    device_name: str = "Accelerator",
    x_limits: tuple[float, float] = X_LIMITS,
    y_limits: tuple[float, float] = Y_LIMITS,
    save_path: Path | str | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Make a roofline chart and optionally save it.

    Hardware configuration uses TFLOP/s and TB/s, while the plotted
    performance and all workload measurements use GFLOP/s.
    Thus the bandwidth roof is memory_tbps * intensity * 1000.
    """
    if peak_tflops <= 0 or memory_tbps <= 0:
        raise ValueError("Peak performance and memory bandwidth must be positive")
    if min(*x_limits, *y_limits) <= 0:
        raise ValueError("Logarithmic plot limits must be positive")

    ridge = peak_tflops / memory_tbps
    peak_gflops = peak_tflops * 1000.0
    memory_gflops = memory_tbps * 1000.0
    x = np.logspace(np.log10(x_limits[0]), np.log10(x_limits[1]), 1000)
    memory_roof = memory_gflops * x
    actual_roof = np.minimum(memory_roof, peak_gflops)

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    format_tensorboard_axes(ax, x_limits, y_limits)

    # Shade the two regimes. Fill down to the plot floor (not zero on log scales).
    left = x <= ridge
    right = x >= ridge
    ax.fill_between(x[left], y_limits[0], actual_roof[left], color="#87b9d6", alpha=0.24)
    ax.fill_between(x[right], y_limits[0], actual_roof[right], color="#e9979b", alpha=0.24)

    ax.plot(x, memory_roof, "--", color="#7db4d8", alpha=0.7, lw=1.7,
            label=f"Memory BW ceiling ({memory_tbps:g} TB/s)")
    ax.axhline(peak_gflops, ls="--", color="#ed9b9e", lw=1.7,
               label=f"Compute ceiling ({peak_gflops:,.0f} GFLOP/s)")
    ax.plot(x, actual_roof, color="#1c75b5", lw=3.2,
            label=f"{device_name} roofline")
    ax.scatter([ridge], [peak_gflops], s=125, facecolors="white", edgecolors="black",
               linewidths=2, zorder=7)
    ax.annotate(f"Ridge point\n{ridge:.0f} FLOP/byte",
                xy=(ridge, peak_gflops), xytext=(55, -45),
                textcoords="offset points", weight="bold", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black"),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, color="black"))

    # ax.text(0.35, 0.48, "MEMORY\nBOUND", transform=ax.transAxes,
    #         ha="center", color="#5b9ecc", weight="bold", fontsize=19)
    # ax.text(0.89, 0.61, "COMPUTE\nBOUND", transform=ax.transAxes,
    #         ha="center", color="#df686c", weight="bold", fontsize=19)

    # All workload markers are identical black dots with black labels.
    for point in points:
        if point.intensity <= 0 or point.performance <= 0:
            raise ValueError(f"Point {point.name!r} has nonpositive coordinates")
        ax.scatter(point.intensity, point.performance, s=20, color="black",
                   zorder=8)
        ax.annotate(point.name, (point.intensity, point.performance),
                    xytext=point.offset, textcoords="offset points",
                    color="black", fontsize=10, weight="semibold")

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="o", linestyle="none",
                          color="black", markersize=8, label="Workloads"))
    labels.append("Workloads")
    ax.legend(handles, labels, loc="lower right", fontsize=10,
              framealpha=0.95, facecolor="white")

    ax.set_title(f"Roofline Model: {device_name}", fontsize=19, weight="bold")
    ax.set_xlabel("FLOP/Byte (log scale)", fontsize=14, fontstyle="italic")
    ax.set_ylabel("GFLOP/s (log scale)", fontsize=14, fontstyle="italic")
    fig.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.17)

    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig, ax


if __name__ == "__main__":
    figure, axes = plot_roofline(
        peak_tflops=PEAK_TFLOPS,
        memory_tbps=MEMORY_TBPS,
        points=POINTS,
        device_name=DEVICE_NAME,
        save_path=OUTPUT_FILE,
    )
    print(f"Saved {OUTPUT_FILE.resolve()}")
    plt.show()
