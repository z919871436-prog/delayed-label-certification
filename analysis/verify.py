"""Independent arithmetic checks of the saved outputs. No optimization or fitting."""
from fractions import Fraction as F
from math import comb
from pathlib import Path
import json,csv,sys,platform
import pandas as pd
import numpy as np
B=Path(__file__).resolve().parent
assert __debug__
def read(key):return pd.read_csv(B/(key+'.csv'))
def fn(t):return max(t,0)
# Closed form verifies the earlier enumeration. Also check joint quota conditioning
# by counting all 3-colour prefixes (low, extra, remaining) with the same counts.
def quotas():
    x=read('quota_exact')
    count=0
    for t in x.itertuples():
        a,l=t.q,t.ell
        prob=F(0);maxg=F(0);D=F(0);E=F(0)
        for k in range(max(0,a+l-16),min(l,a)+1):
            p=F(a-k,16-l)
            f=F(comb(l,k)*comb(16-l,a-k),comb(16,a))
            prob+=f
            maxg+=f*fn(3*p-1)
            D+=f*(3*p>1)
            E+=f*p
        assert (prob,maxg,D,E)==(1,F(str(t.margin)),F(str(t.switch)),F(a,16))
        for prior in range(4,a,4):
            left=16-l
            possible=comb(16,a)*comb(a,prior)
            total=0
            for i in range(l+1):
                for j in range(l+1-i):
                    r=prior-i;s=a-prior-j
                    if min(r,s,left-r-s)<0:continue
                    ways=comb(left,r)*comb(left-r,s)
                    total+=comb(l,i)*comb(l-i,j)*ways
                    p1=F(comb(left-1,r-1)*comb(left-r,s),ways) if r else F(0)
                    p2=p1+(F(comb(left-1,s-1)*comb(left-s,r),ways) if s else F(0))
                    assert p1==F(prior-i,left) and p2==F(a-i-j,left) and p1<=p2
                    count+=1
            assert total==possible
    assert (F(3,130)+F(41,364))/4==F(19,560)
    # §4 two-group, one observation
    for t in [F(0),F(1,2),F(2,3),F(1)]:
        # probabilities of (u=-4,u=1,u=-1,u=4,u=0)
        probs=[F(1,5),F(3,10),t/4,t/4,(1-t)/2]
        assert sum(probs)==1
        assert -sum(a*b for a,b in zip(probs,[-4,1,-1,4,0]))==F(1,2)-3*t/4
        assert probs[0]+probs[2]==F(1,5)+t/4
    return count
def audit():
    x=read('paired_2592')
    z=read('trace_elec')
    assert len(x)==2592 and len(z)==1133
    for t in 'start middle end'.split():
        assert (-x[t]*9360==sum(x[t+'_'+k] for k in 'AHE')).all()
    assert (x.end==x.K2+4*x.P2+x.Q2).all()
    assert (x.middle<=x.start).all()
    assert (x.U1==x.start).all() and (x.U2==x.end).all()
    for t,col,q in [('start','a1',8),('middle','a1',12),('end','a2',12)]:
        h=z[col]-z.S
        e=h*z.m*(5*z.error-1)
        u=np.where(z['rank']<=q,e,np.maximum(-h,h*4))
        assert (u==z['U_'+t]).all()
    assert list(z[['U_start','U_middle','U_end']].sum())==[-6,-13,13]
    assert (z.lag_row==z.source_row-1).all()
    for k in [1,2]:
        assert ((z['score'+str(k)]>=.8)==z['a'+str(k)].astype(bool)).all()
    main=x[(x.cut=='B')&(x.rate==50)]
    assert (main.save.sum(),main.cert.sum(),main.help.sum(),main.rev.sum(),main.cross1.sum(),main.crossh.sum())==(329,135,267,75,2,5)
    f=main[main.save&~main.cert]
    assert len(f)==194 and ((4*f.P>f.Q).sum(),(4*f.P<f.Q).sum(),(4*f.P==f.Q).sum())==(147,44,3)
    assert ((f.K>=0).sum(),(f.K+f.Q<0).sum(),(f.K+4*f.P<0).sum())==(43,119,29)
    assert len(read('extra_19').query('delta<0'))==19
    j=read('arb_all');s=read('segments_all')
    assert len(j)==584 and len(s)==2336 and s.rows.sum()==548320
    for k in ['local','old','end','shift','scalar','fitted_bound']:
        assert (s.groupby('case')[k].sum().sort_index()==j.set_index('case')[k].sort_index()).all()
    assert (j['shift']>=j.scalar).all() and (j.scalar>=j.local).all() and (j.local>=j.end).all()
    assert (j.fitted_bound>=j.end).all()
    assert list((j[['shift','scalar','local','fitted_bound','end']]<0).sum())==[415,424,475,503,503]
    assert (j.local==-1).sum()==24 and (j[j.local==-1].min_distance>2.63e-5).all()
    assert j.min_distance.min()>1.47e-6 and j.fit_gradient.max()<1.75e-9
    h=j[(j.local>=0)&(j.end<0)]
    assert len(h)==28 and (h.upper<0).sum()==4 and (h.lower>=0).sum()==24 and (h.lower==0).sum()==2
    assert (h.fitted_bound<0).all() and (h.lower<=h.upper).all()
    assert ((j.local<0)|(j.upper<0)).sum()==479
    assert h.slack.min()>0
    assert (j[j.end>=0].fitted_bound>=0).all()
    assert ((h.lower==h.upper)&(h.upper<0)).sum()==3
    h[['case','old','end','shift','scalar','local','lower','upper','fitted_bound','n_pairs']].astype({k:int for k in ['lower','upper','n_pairs']}).to_csv(B/'joint_28.csv',index=False)
    return dict(matched_windows=len(x),interval_cases=len(j),parts=len(s),interval_rows=int(s.rows.sum()),negative_witness_bound=int((h.upper<0).sum()),nonnegative_witness=int((h.lower>=0).sum()),verified_ties=int((h.lower==0).sum()),minimum_projected_endpoint_distance=float(j.min_distance.min()),minimum_distance_in_minus_one=float(j[j.local==-1].min_distance.min()),max_fitted_gradient=float(j.fit_gradient.max()))
if __name__=='__main__':
    out=dict(nested_prefix_states=quotas(),**audit())
    print(out)
    (B/'checks.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
