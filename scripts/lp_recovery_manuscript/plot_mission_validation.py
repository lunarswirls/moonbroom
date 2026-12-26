"""Redraw Figure 3 using the date partition from validation_audit.py."""

import argparse
from recovery_paths import BUILD, FIGURES as OUT, RESULTS
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {1: "#146293", 2: "#be5429"}
MARKERS = {1: "o", 2: "^"}
MIN_WINDOWS = 100
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left"})

def plot(legacy=False):
    """Keep the original per-range classification separate from the date audit."""
    directory = RESULTS / "mission_validation/results" if legacy else BUILD / "validation"
    validation, development = ("holdout", "training") if legacy else ("validation", "development")
    filename = "mag_mission_validation_legacy" if legacy else "mag_mission_validation"
    daily = pd.read_csv(directory / "daily_range.csv", dtype={"date": str})
    daily["day"] = pd.to_datetime(daily.date)
    daily = daily[daily["range"].isin([1, 2]) & (daily.windows >= MIN_WINDOWS)]
    hist = pd.read_csv(directory / "residual_histogram.csv")

    for table in (daily, hist):
        if legacy:
            table["role"] = table.role.replace("training_other_range", "training")
        if not table.role.isin(["independent", validation, development]).all():
            raise ValueError(f"Unexpected date classification in {directory}")

    fig = plt.figure(figsize=(7.1, 6.4), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.15])
    ax_med = fig.add_subplot(grid[0])
    ax_rms = fig.add_subplot(grid[1], sharex=ax_med)
    ax_cdf = fig.add_subplot(grid[2])

    for ax, column, label in [(ax_med, "vector_median", "Daily median\n|ΔB| (nT)"),
                              (ax_rms, "vector_rmse", "Daily vector\nRMSE (nT)")]:
        for r in (1, 2):
            d = daily[daily["range"] == r]
            ind = d[d.role == "independent"]
            ax.plot(ind.day, ind[column], MARKERS[r], ms=2.6, color=COLORS[r], alpha=.75, mec="none",
                    label=f"Range {r}, independent day")
            held = d[d.role == validation]
            ax.plot(held.day, held[column], MARKERS[r], ms=6, mfc="none", mec=COLORS[r], mew=1.1,
                    label=f"Range {r}, {validation} day")
            trained = d[d.role == development]
            ax.plot(trained.day, trained[column], "x", ms=5, color=COLORS[r], mew=1.1,
                    label=f"Range {r}, {development} day")
        ax.set_yscale("log")
        ax.set_ylabel(label)
        ax.grid(axis="y", color=".9", lw=.6)
    ax_med.tick_params(labelbottom=False)
    ax_rms.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax_rms.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    handles, labels = ax_med.get_legend_handles_labels()
    ax_med.legend(handles, labels, ncol=3, fontsize=7, frameon=False, loc="upper left",
                  bbox_to_anchor=(0, 1.32), handletextpad=.3, columnspacing=1.0)
    ax_med.set_title("(a)", loc="left", x=-.1, fontweight="bold")
    ax_rms.set_title("(b)", loc="left", x=-.1, fontweight="bold")

    styles = {"independent": "-", validation: "--", development: ":"}
    for r in (1, 2):
        for role, ls in styles.items():
            h = hist[(hist["range"] == r) & (hist.role == role)].sort_values("hi")
            if h.empty:
                continue
            cdf = h["count"].cumsum() / h["count"].sum()
            ax_cdf.plot(h.hi, cdf, ls, color=COLORS[r], lw=1.6 if role == "independent" else 1.2,
                        label=f"Range {r}, {role} ({h['count'].sum():,} windows)")
    ax_cdf.set_xscale("log")
    ax_cdf.set_xlim(1e-3, 10)
    ax_cdf.set_ylim(0, 1.001)
    ax_cdf.set_xlabel("Five-second vector residual |ΔB| (nT)")
    ax_cdf.set_ylabel("Cumulative fraction\nof windows")
    ax_cdf.grid(color=".9", lw=.6)
    ax_cdf.legend(fontsize=7, frameon=False, loc="lower right")
    ax_cdf.set_title("(c)", loc="left", x=-.1, fontweight="bold")

    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"{filename}.{extension}", dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true", help="Plot the original per-range roles separately")
    plot(parser.parse_args().legacy)
