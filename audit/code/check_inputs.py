"""Validate the six local archives and the exact splits without training."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import fit
root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fitplus", root/"refit/code/fitplus.py")
other = importlib.util.module_from_spec(spec)
spec.loader.exec_module(other)
fit.lock()
ref = pd.read_csv(root/"evidence/frozen/audit/results/models.csv").query("model=='RF'").set_index('task')
assert set(ref.index) == set(fit.names)
for name in fit.names:
    x,y,raw,target,features = fit.read(name)
    x2,y2,raw2,t2,f2 = other.read(name)
    assert np.array_equal(x,x2) and np.array_equal(y,y2) and (raw,target,list(features)) == (raw2,t2,list(f2))
    row = ref.loc[name]
    n = len(y)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert (raw,n,target,x.shape[1]) == (row.raw,row.n,row.target,row.features)
    a,b,c = n//2,n*6//10,n*7//10
    lengths = (a,b-a,c-b,n-c)
    assert lengths == (row.training,row.tolerance_n,row.calibration,row.test)
    print(name, n, lengths, flush=True)
