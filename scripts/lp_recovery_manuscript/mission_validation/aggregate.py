"""Aggregate per-window comparisons (compare_day.py) into compact validation tables in results/."""

import numpy as np
import pandas as pd


from paths import BANK, RESULTS as OUT, WINDOWS

OUT.mkdir(exist_ok=True)
bank = pd.read_csv(BANK)
bank = bank[bank.fit_valid & bank.validation_pass.astype(bool)]

role = {}   # (YYYYMMDD, range) -> training / holdout
for _, r in bank.iterrows():
    for d in str(r.training_date).split(","):
        role[(d.replace("-", ""), int(r.range))] = "training"
    for col in ("validation_date", "secondary_validation_date"):
        if isinstance(r[col], str):
            role.setdefault((r[col].replace("-", ""), int(r.range)), "holdout")
# Any date used to fit some model is excluded from the independent set for every range.
fit_dates = {d for (d, _), v in role.items() if v == "training"}


def stats(g):
    d = g[["res_x", "res_y", "res_z"]].to_numpy(); v = np.sqrt((d*d).sum(1))
    out = dict(windows=len(g), days=g["date"].nunique() if "date" in g else 1, vector_rmse=np.sqrt((v*v).mean()),
               vector_median=np.median(v), vector_p95=np.percentile(v, 95))
    for k, i in zip("xyz", range(3)):
        out["bias_"+k] = d[:, i].mean(); out["rmse_"+k] = np.sqrt((d[:, i]**2).mean())
    return pd.Series(out)


frames, summaries = [], []
for f in sorted(WINDOWS.glob("*.summary.csv")):
    summaries.append(pd.read_csv(f, dtype={"date": str}))
    w = WINDOWS / f.name.replace(".summary.csv", ".csv.gz")
    if w.exists():
        x = pd.read_csv(w, usecols=["utc", "reason", "range", "quality_any", "res_x", "res_y", "res_z", "ref_x", "ref_y",
                                    "ref_z", "b_rms", "isun", "alt_km"])
        x = x[x.reason == "matched"].drop(columns=["reason", "utc"]); x["date"] = f.name[:8]; frames.append(x)
summary = pd.concat(summaries, ignore_index=True).fillna(0)
summary.to_csv(OUT / "day_denominators.csv", index=False)
w = pd.concat(frames, ignore_index=True)
w["range"] = w["range"].astype(int)
w["role"] = [role.get((d, r), "training_other_range" if d in fit_dates else "independent")
             for d, r in zip(w.date, w["range"])]
w["bref"] = np.sqrt(w.ref_x**2 + w.ref_y**2 + w.ref_z**2)

daily = w.groupby(["date", "range", "role"]).apply(stats, include_groups=False).reset_index()
daily["median_b_rms"] = w.groupby(["date", "range"]).b_rms.median().to_numpy()
daily["median_bref"] = w.groupby(["date", "range"]).bref.median().to_numpy()
daily.to_csv(OUT / "daily_range.csv", index=False)
w.groupby(["role", "range"])[w.columns].apply(stats).to_csv(OUT / "pooled_role_range.csv")
w.groupby(["role"])[w.columns].apply(stats).to_csv(OUT / "pooled_role.csv")

ind = w[w.role == "independent"]
strat = []
for name, col, edges in [("b_rms", "b_rms", [0, .05, .1, .2, .5, 1, 2, np.inf]),
                         ("bref", "bref", [0, 2, 5, 10, 20, 50, np.inf]),
                         ("alt_km", "alt_km", [0, 30, 50, 80, 120, np.inf])]:
    for (r, b), g in ind.groupby(["range", pd.cut(ind[col], edges, right=False)], observed=True):
        strat.append(dict(variable=name, range=r, bin=str(b), **stats(g)))
for col in ("isun", "quality_any"):
    for (r, b), g in ind.groupby(["range", col]):
        strat.append(dict(variable=col, range=r, bin=str(b), **stats(g)))
pd.DataFrame(strat).to_csv(OUT / "strata_independent.csv", index=False)

# Per-day distribution of independent-day vector RMSE, by range (days with >= 500 matched windows).
dd = daily[(daily.role == "independent") & (daily.windows >= 500)]
rows = []
for r, g in dd.groupby("range"):
    q = g.vector_rmse.quantile([.1, .25, .5, .75, .9])
    rows.append(dict(range=r, days=len(g), p10=q[.1], p25=q[.25], median=q[.5], p75=q[.75], p90=q[.9],
                     frac_lt_0p2=(g.vector_rmse < .2).mean(), frac_lt_0p5=(g.vector_rmse < .5).mean(),
                     frac_lt_1=(g.vector_rmse < 1).mean(), worst=g.sort_values("vector_rmse").date.iloc[-5:].tolist()))
pd.DataFrame(rows).to_csv(OUT / "independent_day_distribution.csv", index=False)
print(pd.read_csv(OUT / "pooled_role_range.csv").to_string())
print(pd.DataFrame(rows).to_string())
