"""Generate manuscript figures from the T9 LP MAG/ER bundle.

Shared locations for the LP recovery manuscript scripts: final figures are written to the manuscript
repository (FIGURES), raw tables and caches to a parallel folder on T9 (RESULTS)."""
from pathlib import Path
from xml.etree import ElementTree as ET

import cdflib
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path("/Volumes/T9/moon/lp_mager_pseudocal/data")
MOONBROOM = Path(__file__).resolve().parents[2]
FIGURES = Path.home() / "Documents/code/LPMAG-Data-Recovery/figures"   # final figures only
RESULTS = Path("/Volumes/T9/moon/LPMAG-Data-Recovery_outputs")         # raw outputs
OUT = FIGURES
COLORS = ["#146293", "#be5429", "#397858"]
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left"})


def labels(collection):
    return {p.stem.split("_")[-2]: p for p in (DATA / collection).glob("*/lp*_v01.xml")}


def array_info(path, name):
    tree = ET.parse(path)
    array = tree.find(f".//{{*}}Array_1D[{{*}}name='{name}']")
    return (int(array.findtext("{*}Axis_Array/{*}elements")),
            int(array.findtext("{*}offset")))


def save(fig, name):
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def mission(raw, pcal):
    assert raw.keys() == pcal.keys()
    rows = []
    for day in sorted(raw):
        count, _ = array_info(raw[day], "Epoch")
        length, offset = array_info(pcal[day], "calibration_valid")
        assert count == length
        flags = np.fromfile(pcal[day].with_suffix(".cdf"), np.uint8, count=length, offset=offset)
        assert flags.size == count and np.all(flags <= 1)
        rows.append((pd.Timestamp(day), count, int(flags.sum())))
    df = pd.DataFrame(rows, columns=["UTC", "raw", "valid"]).set_index("UTC").asfreq("D")
    fraction = 100 * df.valid / df.raw
    print(df.sum(), "overall valid %", 100 * df.valid.sum() / df.raw.sum(), flush=True)
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.2), sharex=True, layout="constrained")
    for col, label, color in zip(["raw", "valid"], ["Raw", "Pseudocalibrated"], COLORS):
        axes[0].plot(df.index, df[col] / 1000, ".", color=color, ms=2.6, label=label)
    axes[0].legend(ncol=2, loc="lower left")
    axes[0].set_ylabel("Samples per day\n(thousands)")
    axes[1].plot(df.index, fraction, ".", ms=2.6, color=COLORS[1])
    axes[1].set_ylabel("Valid / raw (%)")
    for ax, title in zip(axes, ["(a)  Recovered 9 Hz MAG samples", "(b)  Pseudocalibration coverage"]):
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=.2)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axes[1].set_xlabel("UTC date")
    save(fig, "mag_mission_coverage")


def example(raw, pcal):
    r, p = [cdflib.CDF(path.with_suffix(".cdf")) for path in (raw, pcal)]
    epoch = r.varget("Epoch")
    assert np.array_equal(epoch, p.varget("Epoch"))
    start = cdflib.cdfepoch.compute_tt2000([1998, 11, 8, 6, 0, 0, 0, 0, 0])
    seconds = (epoch - start) / 1e9
    idx = (seconds >= 0) & (seconds < 60)
    valid = p.varget("calibration_valid")[idx] == 1
    counts = r.varget("counts_signed")[idx]
    assert np.array_equal(counts, p.varget("counts_signed")[idx])
    print("Example samples, valid, range:", len(counts), valid.sum(), np.unique(r.varget("range")[idx]))
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 5.2), sharex=True, layout="constrained")
    for ax, var, title, unit in zip(axes, ["counts_signed", "B_SC", "B_SCD"],
            ["(a)  Raw sensor output", "(b)  Pseudocalibrated field in the spinning spacecraft frame",
             "(c)  Pseudocalibrated field in the despun spacecraft frame"], ["Counts", "Field (nT)", "Field (nT)"]):
        values = counts if var == "counts_signed" else np.where(valid[:, None], p.varget(var)[idx], np.nan)
        for k, color in enumerate(COLORS):
            ax.plot(seconds[idx], values[:, k], color=color, lw=.9, label="XYZ"[k])
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(ncol=3, loc="upper right", fontsize=8)
    axes[-1].set(xlim=(0, 60), xlabel="Seconds after 06:00:00 UTC on 8 November 1998")
    save(fig, "mag_native_frame_comparison")


if __name__ == "__main__":
    raw, pcal = labels("mag_9hz_raw"), labels("mag_9hz_pcal")
    example(raw["19981108"], pcal["19981108"])
    mission(raw, pcal)
