"""Compute table entries from integer sums with a single rounding step."""
from pathlib import Path
import pandas as pd
from decimal import Decimal,ROUND_HALF_UP
r=Path(__file__).resolve().parents[1]
x=pd.read_csv(r/'reference/paired_2592.csv').query("cut=='B' and rate==50")
tab=pd.read_csv(r/'reference/task_table.csv')
labels=['Tetouan','Appliances',r'Office CO$_2$',r'Beijing PM$_{2.5}$','Elec2','Bank']
out=[]
for label,t in zip(labels,tab.itertuples()):
    a=x[x.task==t.task]
    v=a[a.delta<0]
    assert len(a)==108 and len(v)==t.save and (v.U<0).sum()==t.cert
    assert (a.middle<a.start).sum()==t.help and ((a.middle<a.start)&(a.start<a.end)).sum()==t.rev
    def fmt(value):
        return str((Decimal(int(value))/Decimal(len(v))).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))
    out.append(f'{label} & {t.cert}/{t.save} & {t.rev}/{t.help} & \u0024{fmt(v.K.sum())}\u0024 & {fmt(4*v.P.sum())} & {fmt(v.Q.sum())}'+r'\\')
assert out==(r/'source/tables/tasks.tex').read_text().splitlines()
print('Task table verified.')
