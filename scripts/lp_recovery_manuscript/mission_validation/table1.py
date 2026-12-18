"""Exact pooled statistics for manuscript Table 1 (training rows include dates used to fit the other range)."""
import numpy as np, pandas as pd
import aggregate_roles as R
from paths import RESULTS, WINDOWS
fr = []
for f in sorted(WINDOWS.glob("*.csv.gz")):
    w = pd.read_csv(f, usecols=["utc", "reason", "range", "res_x", "res_y", "res_z"]); w = w[(w.reason == "matched")].copy()
    w["date"] = f.name[:8]; w["role"] = [R.role_of(f.name[:8], int(r)) for r in w["range"]]; fr.append(w)
w = pd.concat(fr); w["role"] = w.role.replace("training_other_range", "training")
rows = []
for (r, role), g in w.groupby(["range", "role"]):
    d = g[["res_x", "res_y", "res_z"]].to_numpy(); v = np.sqrt((d*d).sum(1))
    rows.append(dict(range=r, role=role, days=g.date.nunique(), windows=len(g), median=np.median(v),
                     p95=np.percentile(v, 95), p99=np.percentile(v, 99), rmse=np.sqrt((v*v).mean()),
                     rmse_trim99=np.sqrt((v[v <= np.percentile(v, 99)]**2).mean()),
                     **{f"rmse_{k}": np.sqrt((d[:, i]**2).mean()) for i, k in enumerate("xyz")},
                     **{f"bias_{k}": d[:, i].mean() for i, k in enumerate("xyz")}))
pd.DataFrame(rows).to_csv(RESULTS / "table1_role_range.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string())
