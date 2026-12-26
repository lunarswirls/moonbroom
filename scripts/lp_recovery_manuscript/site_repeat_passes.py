"""Plot three tracks each at Abel, Crozier and SPA using the Reiner Gamma routines.

Run with the reference tracks and v01 bundle available.
"""

from recovery_paths import ROOT
import numpy as np
import pandas as pd
from reiner_repeat_pass import GRID, finish_profiles, gradient, plot_pass, plt, profile
from site_gradients import geometry

NAMES = {"P021": "abel", "P065": "crozier", "SPA": "spa"}
# Two repeat passes discussed for each site, plus the largest peak displacement
# at Abel or the largest fractional gradient reduction at Crozier and SPA.
PAIRS = {
    "P021": ("04-21 21:59", "04-21 23:51"),
    "P065": ("03-01 02:21", "07-01 23:46"),
    "SPA": ("07-05 18:00", "07-05 19:51"),
}


def main():
    rows = pd.read_csv(ROOT / "analysis/full_profile_crossings.csv", parse_dates=["utc"])
    accepted = rows[rows.accepted & rows.site.isin(NAMES)].set_index(["site", "utc"])
    sites = {}
    for site in NAMES:
        coords = accepted.loc[site, ["lat_deg", "lon_deg_e"]].drop_duplicates()
        (sites[site],) = coords.itertuples(index=False, name=None)

    profiles = {}
    for site, day, t, s, utc, delta, alt in geometry(sites):
        key = site, utc
        if key not in accepted.index:
            continue
        row = accepted.loc[key]
        x, y, _, u, v, _, _ = profile(day, t, s)
        g, h = gradient(x, y), gradient(u, v)
        lon = (sites[site][1] + delta + 180) % 360 - 180
        np.testing.assert_allclose(
            [lon, alt, g.max(), h.max(), GRID[g.argmax()], GRID[h.argmax()]],
            [row.crossing_lon_deg_e, row.median_alt_km, row.native_nT_km,
             row.mean5_nT_km, row.native_peak_km, row.mean5_peak_km],
            atol=1e-6, rtol=0,
        )
        profiles[key] = utc, lon, alt, x, y, u, v, g, h
    if set(accepted.index) != profiles.keys():
        raise ValueError(f"Missing tracks: {set(accepted.index) - profiles.keys()}")

    for site, name in NAMES.items():
        passes = accepted.loc[site]
        pair = passes.index[passes.index.strftime("%m-%d %H:%M").isin(PAIRS[site])]
        score = ((passes.native_peak_km - passes.mean5_peak_km).abs()
                 if site == "P021" else passes.reduction_pct)
        times = pair.union(pd.DatetimeIndex([score.idxmax()])).sort_values()
        assert len(times) == 3
        height = 1.84 * len(times) + .95
        fig, axes = plt.subplots(len(times), 2, figsize=(10, height), sharex="col", squeeze=False)
        fig.subplots_adjust(left=.085, right=.98, top=1-.32/height, bottom=.97/height,
                            hspace=.46, wspace=.22)
        for pair, utc in zip(axes, times):
            plot_pass(pair, *profiles[site, utc], field_limit=105)
        finish_profiles(fig, axes)
        fig.savefig(ROOT / f"figures/{name}_repeat_pass.pdf")
        plt.close(fig)
        print(name, len(passes), "verified tracks, plotted", times)


if __name__ == "__main__":
    main()
