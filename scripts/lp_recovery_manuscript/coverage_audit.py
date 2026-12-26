"""Reconcile the v01 interface specification with the released daily MAG products."""
from recovery_paths import ANALYSIS, BUNDLE as bundle
from collections import Counter
import re
import cdflib
import numpy as np
import pandas as pd

spec = (bundle / 'document/lp_pcal_sis.txt').read_text()
inventory = {k:int(v) for k,v in re.findall(r'^  (\w+)\s+(\d+)$', spec, re.M)}
status = {int(i):name for i,name in re.findall(r'^\s+(\d+)\s+(\w+)$', spec.split('8. MAG calibration_status codes')[1].split('9. Coverage')[0], re.M)}
failures = Counter(re.findall(r'ValueError: (.*)',spec.split('Shards that failed processing')[1]))
print(failures,flush=True)
files = sorted((bundle/'data/mag_9hz_pcal').glob('*/lp*_v01.cdf'))
assert len(files)==inventory['mag9_files']
counts = np.zeros((len(status),2),dtype=np.int64)
for j,path in enumerate(files):
    c = cdflib.CDF(path)
    code = c.varget('calibration_status').astype(int)
    valid = c.varget('calibration_valid') == 1
    assert np.array_equal(valid,code==0)
    irregular = (c.varget('quality_flags') & (1<<28)) != 0
    counts[:,0] += np.bincount(code,minlength=len(status))
    counts[:,1] += np.bincount(code[irregular],minlength=len(status))
    if j%100==0:
        print(j,counts.sum(axis=0),flush=True)
assert counts[:,0].sum()==inventory['mag9_records_released']==inventory['mag9_rows']-inventory['mag9_rows_without_utc']
assert counts[:,1].sum()==inventory['mag9_rows_utc_irregular']
out=pd.DataFrame({'code':range(len(status)), 'reason':[status[i] for i in range(len(status))],
                  'timed_samples':counts[:,0], 'including_utc_irregular':counts[:,1]})
out.to_csv(ANALYSIS / 'coverage_status.csv',index=False)
print(out.to_string(index=False))
