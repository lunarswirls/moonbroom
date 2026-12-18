"""LaTeX rows for Supplementary Table S1: every MAG bank model with fitting-stage and full-day holdout RMSE."""
import numpy as np
import pandas as pd

from paths import BANK, T9_RESULTS as RES
bank = pd.read_csv(BANK).sort_values(["valid_from", "range"])
daily = pd.read_csv(RES / "daily_range.csv", dtype={"date": str})
full = {(d, r): (n, e) for d, r, n, e in daily[["date", "range", "windows", "vector_rmse"]].itertuples(index=False)}


def fmt_day(s):
    return ", ".join(pd.Timestamp(x).strftime("%d %b").lstrip("0") for x in str(s).split(","))


lines = []
for _, m in bank.iterrows():
    accepted = bool(m.fit_valid) and bool(m.validation_pass)
    key = (str(m.validation_date).replace("-", ""), int(m["range"]))
    n_full, e_full = full.get(key, (np.nan, np.nan))
    cells = [m.cohort.replace("_", r"\_"), str(int(m["range"])),
             f"{fmt_day(m.valid_from[:10])}--{fmt_day(str(pd.Timestamp(m.valid_to) - pd.Timedelta(days=1))[:10])}",
             fmt_day(m.training_date), fmt_day(m.validation_date),
             f"{int(m.n_validation):,}", "--" if np.isnan(m.validation_rmse_nt) else f"{m.validation_rmse_nt:.3f}",
             "--" if np.isnan(n_full) or not accepted else f"{int(n_full):,}",
             "--" if np.isnan(e_full) or not accepted else f"{e_full:.3f}",
             "yes" if accepted else "no"]
    lines.append(" & ".join(cells) + r" \\")
(RES / "table_s1_rows.tex").write_text("\n".join(lines) + "\n")
print(len(lines), "rows")
