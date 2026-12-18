"""Tail statistics quoted in the manuscript (written to results/tail_stats.json).

Large residuals by gain range (all date roles), isolated outliers (>1 nT with matched neighbours, if any,
<= 0.5 nT) and their association with segment edges, gain-range changes and archived variability.
"""
import json
import numpy as np, pandas as pd
from paths import RESULTS, WINDOWS
out = dict(by_range={}, isolated={})
iso_n = iso_edge = iso_rchg = all_n = all_edge = all_rchg = 0; iso_brms = []; all_brms = []; v_all = []
for f in sorted(WINDOWS.glob("*.csv.gz")):
    w = pd.read_csv(f, usecols=["utc", "reason", "range", "res_x", "res_y", "res_z", "b_rms"])
    mt = (w.reason == "matched").to_numpy(); v = np.sqrt(w.res_x**2 + w.res_y**2 + w.res_z**2).to_numpy()
    prev = np.r_[False, mt[:-1]]; nxt = np.r_[mt[1:], False]; edge = mt & ~(prev & nxt)
    r = w["range"].to_numpy(); rchg = mt & ((np.r_[r[0], r[:-1]] != r) | (np.r_[r[1:], r[-1]] != r))
    vn = np.where(mt, np.nan_to_num(v), 0.0)
    iso = mt & (vn > 1) & (np.r_[0, vn[:-1]] <= 0.5) & (np.r_[vn[1:], 0] <= 0.5)
    iso_n += iso.sum(); iso_edge += (iso & edge).sum(); iso_rchg += (iso & rchg).sum()
    all_n += mt.sum(); all_edge += edge.sum(); all_rchg += rchg.sum()
    iso_brms += list(w.b_rms[iso]); all_brms += list(w.b_rms[mt])
    v_all.append(pd.DataFrame(dict(range=r[mt], v=v[mt])))
v_all = pd.concat(v_all)
for rg, g in v_all.groupby("range"):
    v = g.v.to_numpy(); sq = v*v; d = dict(windows=int(len(v)))
    for thr in (0.2, 0.5, 1.0):
        m = v > thr; d[f"frac_gt_{thr}"] = float(m.mean()); d[f"mse_share_gt_{thr}"] = float(sq[m].sum()/sq.sum())
    out["by_range"][int(rg)] = d
out["windows_gt_1nT_all_ranges"] = int((v_all.v > 1).sum())
out["isolated"] = dict(count=int(iso_n), frac_of_matched=float(iso_n/all_n), edge_frac=float(iso_edge/iso_n),
                       range_change_frac=float(iso_rchg/iso_n), all_edge_frac=float(all_edge/all_n),
                       all_range_change_frac=float(all_rchg/all_n), median_b_rms=float(np.median(iso_brms)),
                       all_median_b_rms=float(np.median(all_brms)), frac_b_rms_gt1=float(np.mean(np.array(iso_brms) > 1)),
                       all_frac_b_rms_gt1=float(np.mean(np.array(all_brms) > 1)))
json.dump(out, open(RESULTS / "tail_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
