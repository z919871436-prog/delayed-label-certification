"""Compare regenerated integer log quantities, independently of gzip headers."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]
def check(a,b,cols=None):
    x,y=(pd.read_csv(f,low_memory=False) for f in (a,b))
    cols=cols or list(x)
    pd.testing.assert_frame_equal(x[cols],y[cols],check_dtype=False,check_exact=False,atol=1e-11,rtol=1e-10)
    print('Matched',a.name,len(x),flush=True)
for f in ['scores','paths','frontiers','predictor_change','audit']:
    p=Path('audit/results')/(f+'.csv.gz')
    check(r/p,r/'evidence/frozen'/p)
check(r/'refit/data/primary_pairs.csv',r/'evidence/frozen/refit/data/primary_pairs.csv')
check(r/'regions/data/cases.csv.gz',r/'evidence/frozen/regions/data/cases.csv.gz')
for f in ['task_table','design_account','budget','paired_2592','quota_exact']:
    check(r/'analysis'/(f+'.csv'),r/'reference'/(f+'.csv'))
check(r/'analysis/joint_28.csv',r/'reference/joint_28.csv',['case','old','end','shift','scalar','local','fitted_bound'])
# Alternative witnesses can attain the same sign with different search paths.
for key in ['lower','upper']:
    left=pd.read_csv(r/'analysis/joint_28.csv')[key]
    right=pd.read_csv(r/'reference/joint_28.csv')[key]
    assert ((left<0)==(right<0)).all()
print('Witness signs agree.')
