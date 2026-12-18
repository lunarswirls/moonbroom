"""Log-binned histograms of five-second vector residual norm by role and range (for the ECDF panel)."""
import numpy as np, pandas as pd
import aggregate_roles as R
from paths import RESULTS, WINDOWS
edges = np.r_[0, np.logspace(-4, 2, 241)]
H = {}
for f in sorted(WINDOWS.glob("*.csv.gz")):
    w = pd.read_csv(f, usecols=["utc", "reason", "range", "res_x", "res_y", "res_z"]); w = w[(w.reason == "matched")]
    d = f.name[:8]; v = np.sqrt(w.res_x**2 + w.res_y**2 + w.res_z**2).to_numpy()
    for r in np.unique(w["range"]):
        key = (R.role_of(d, int(r)), int(r))
        H[key] = H.get(key, 0) + np.histogram(v[w["range"].to_numpy() == r], edges)[0]
rows = [dict(role=k[0], range=k[1], lo=edges[i], hi=edges[i+1], count=c) for k, h in H.items() for i, c in enumerate(h) if c]
pd.DataFrame(rows).to_csv(RESULTS / "residual_histogram.csv", index=False)
