import json,numpy as np, itertools as it
from mathx import F,capacity,ordered,cond
import bounds as ref
from scipy.optimize import linprog
from pathlib import Path
from collections import Counter
rng=np.random.default_rng(1221)
out=Counter()
def r(n):return int(rng.integers(n))
for _ in range(2400):
    n=r(14)+1;m=r(10)+1
    ww=rng.integers(0,5,size=n).tolist()
    ints=[]
    for j in range(m):
        l=r(n);ints.append((l,l+1+r(n-l)))
    v=capacity(ww,ints,4)
    for b in range(5):
        val=max(sum(ww[j] for j in set().union(*(range(x,y) for x,y in ss))) for ss in it.combinations(ints,min(m,b)))
        assert v[b]==val
        out['interval_checks']+=1
for _ in range(1500):
    P=r(13);Q=r(13);K=r(61)-40;w=r(9)+2
    for kn in (False,True):
        T=ordered(P,Q,K,w,kn)
        for h,z in zip(T,[0,F(1,10),F(1,4)]):
            assert h==ref.envelope(P,Q,K,w,z,known=kn)[1]
            out['order_checks']+=1
        y=ref.breakdown(P,Q,K,w,known=kn)
        assert T[-1]==('inf' if y is None else str(y))
        out['frontier_checks']+=1
        def evidence(p):
            a=r(p+1);return a,r(a+1),0 if kn else r(p+1-a)
        g=evidence(P),evidence(Q)
        pair=ref.conditional(P,Q,K,w,0,g,known=kn)
        assert cond(P,Q,K,w,g,kn)==(None if pair is None else pair[1])
        out['rectangle_checks']+=1
# Maximum coverage: continuous relaxation's dual rounded to rational feasibility.
def lp(A,b):
    n,m=A.shape
    y=linprog(np.r_[np.zeros(m),-np.ones(n)],A_ub=np.r_[np.c_[np.ones((1,m)),np.zeros((1,n))],np.c_[-A,np.eye(n)]],b_ub=np.r_[b,np.zeros(n)],bounds=(0,1),method='highs')
    assert y.success
    # t,pi dual to budget,coverage rows. Set upper bound dual variables by exact positive part.
    scale=10**7
    vals=np.maximum(0,np.rint(-y.ineqlin.marginals*scale).astype('int64'))
    t=vals[0];pi=vals[1:]
    val=int(b*t+np.maximum(0,A.T@pi-t).sum()+np.maximum(0,scale-pi).sum())
    return F(val,scale)
lpdata=[]
for h in range(201):
    if h==0:
        # All pairs of 4 as points, choose two stars.
        A=np.array([[int(i in pair) for i in range(4)] for pair in it.combinations(range(4),2)]);b=2
    else:A=(rng.random((14,9))<.32).astype(int);b=1+r(4)
    exact=max(A[:,ss].any(axis=1).sum() for ss in it.combinations(range(A.shape[1]),b))
    bound=lp(A,b)
    assert bound>=exact
    lpdata.append([h,b,int(exact),str(bound)])
    out['lp_checks']+=1
    out['lp_above_integer_optimum']+=int(bound>exact)
    out['lp_loose_after_floor']+=int(int(bound)>exact)
    for u in range(71):
        assert not (5*bound<=u and 5*exact>u)
        out['safe_stop_checks']+=1
        out['foregone_stops']+=int(5*bound>u>=5*exact)
Path('results/lp.csv').write_text('case,budget,optimum,dual_upper\n'+''.join(','.join(map(str,row))+'\n' for row in lpdata))
def ipw(quota):
    possible=[(a,b) for a,b in it.product(range(2),repeat=2) if not quota or a+b==1]
    n=len(possible)
    return dict(states=possible,expectation=str(F(sum(a for a,b in possible),n)),marginal_ipw=str(F(sum(2*b*a for a,b in possible),n)),
                fixed_contrast_1_ipw=str(F(sum(2*b for a,b in possible),n)))
d=dict(status='PASS',checks=out,quota=ipw(True),independent=ipw(False),lp_gap_example=lpdata[0])
Path('qa/math.json').write_text(json.dumps(d,indent=2))
print(d)
