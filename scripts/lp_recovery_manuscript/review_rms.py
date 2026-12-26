"""Exploratory in-window fit. The manuscript uses held-out neighbors in archive_rms."""
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import pandas as pd

from archive_rms import HERE, window_data


def process(day):
    data = window_data(day)
    if data is None:
        return None
    windows, cdf = data.windows, data.cdf
    samples = data.order[data.indices]
    magnitude = np.linalg.norm(cdf.varget("B_SCD")[samples].astype(float), axis=-1)
    phase = np.deg2rad(cdf.varget("spin_phase")[samples].astype(float))
    design = np.stack([np.ones_like(phase), np.sin(phase), np.cos(phase),
                       np.sin(2*phase), np.cos(2*phase), magnitude], axis=-1)
    gram = design.transpose(0, 2, 1) @ design
    fit = np.linalg.solve(gram[:, :5, :5], gram[:, :5, 5:])
    residual = np.sqrt(np.maximum(0, (gram[:, 5, 5] - np.sum(fit[:, :, 0]*gram[:, :5, 5], axis=1))/45))
    return pd.DataFrame(dict(date=day, gain=windows.range, arch=windows.b_rms,
                             native=magnitude.std(axis=1), resid=residual))


if __name__ == "__main__":
    days = pd.read_csv(HERE / "validation_dates.csv")
    with ProcessPoolExecutor(int(os.getenv("LP_WORKERS", "4"))) as pool:
        values = pd.concat(pool.map(process, days[days.role == "independent"].date), ignore_index=True)
    for gain, group in values.groupby("gain"):
        delta = group.native - group.arch
        print(gain, len(group), group.date.nunique(), group.median().to_dict(),
              delta.median(), delta.abs().median(), (delta > 0).mean(),
              group.native.corr(group.arch, method="spearman"), (group.resid - group.arch).median())
        daily = group.groupby("date")[["native", "arch"]].median()
        print("days positive", (daily.native > daily.arch).sum(), "of", len(daily),
              "median", (daily.native - daily.arch).median())
