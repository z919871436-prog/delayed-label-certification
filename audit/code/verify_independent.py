"""Independent oracle: enumerate individual missing/correct/error states directly.
Run with Python 3.10+ and the local bounds.py. No file, data, random or network input.
"""
from fractions import Fraction as F
from itertools import product, combinations
from collections import Counter
from math import ceil
import json
import bounds as formula

count=Counter()
def check(key,actual,oracle,witness):
    if actual!=oracle:
        raise AssertionError((key,witness,actual,oracle))
    count[key]+=1

def raw_cost(accept,value,W,C):
    # In units of 1/C. W is the integer cost of publishing an error.
    if value is None:
        return 0
    if not accept:
        return C
    return W if value else 0

def diff(new,old,x,W,C):
    return raw_cost(new,x,W,C)-raw_cost(old,x,W,C)

def direct(row,p,W,C):
    return sum(diff(h<p,h>=p,x,W,C) for h,x in enumerate(row))
def restriction(row,p):
    left=[x for x in row[:p] if x is not None]
    right=[x for x in row[p:] if x is not None]
    if not left or not right:
        return F(0)
    return max(F(0),F(sum(left),len(left))-F(sum(right),len(right)))

prices=[F(3,2),F(2),F(3),F(5),F(11,3)]
def check_endpoints():
    for n in range(8):
        for p in range(n+1):
            for kn in [True,False]:
                rows=list(product([0,1] if kn else [None,0,1],repeat=n))
                cuts=[restriction(z,p) for z in rows]
                points=sorted(set(cuts)|{F(1),F(0)})
                grid=points+[(a+b)/2 for a,b in zip(points,points[1:])]
                for w in prices:
                    W,C=w.numerator,w.denominator
                    values=[direct(z,p,W,C) for z in rows]
                    for eps in grid:
                        valid=[v for v,d in zip(values,cuts) if d<=eps]
                        got=formula.envelope(p,n-p,0,w,eps,known=kn)
                        check("fixed" if kn else "unknown",got,
                              (F(min(valid),C),F(max(valid),C)),(p,n-p,w,eps))
                    # K endpoints, equality, interiors and two unbounded tails.
                    costs=sorted({F(-v,C) for v in values})
                    ks=costs+[costs[0]-1,costs[-1]+1]+[(a+b)/2 for a,b in zip(costs,costs[1:])]
                    # Collapse duplicates of individual records only after scoring all.
                    distinct=set(zip(cuts,values))
                    for k in ks:
                        eps=min((t for t,v in distinct if v*k.denominator+C*k.numerator>=0),default=None)
                        got=formula.breakdown(p,n-p,k,w,known=kn)
                        check("break_known" if kn else "break_unknown",got,eps,(n,p,w,k))
                        if eps is not None:
                            check("threshold_equality",formula.envelope(p,n-p,k,w,eps,known=kn)[1]>=0,True,(n,p,w,k))

def triple(part):
    return sum(x in (0,1) for x in part),part.count(1),part.count(None)
def check_disclosures():
    for n in range(6):
        for p in range(n+1):
            for kn in [True,False]:
                symbols=(0,1) if kn else (None,0,1)
                for observation in product(symbols+('?',),repeat=n):
                    # Generate all compatible individual worlds without aggregate formulas.
                    rows=list(product(*(symbols if x=='?' else (x,) for x in observation)))
                    cuts=[restriction(z,p) for z in rows]
                    levels=sorted(set(cuts)|{F(1),F(0)})
                    grid=levels+[(a+b)/2 for a,b in zip(levels,levels[1:])]
                    info=(triple(observation[:p]),triple(observation[p:]))
                    for w in [F(3,2),F(3),F(5)]:
                        W,C=w.numerator,w.denominator
                        k=F(-2,3)
                        costs=[direct(z,p,W,C) for z in rows]
                        for eps in grid:
                            valid=[v for v,d in zip(costs,cuts) if d<=eps]
                            expected=(k+F(min(valid),C),k+F(max(valid),C)) if valid else None
                            got=formula.conditional(p,n-p,k,w,eps,info,known=kn)
                            key="conditional_known" if kn else "conditional_unknown"
                            check(key if valid else "incompatible",got,expected,(n,p,observation,w,eps))
                        g=observation[:p].count(0)+observation[p:].count(1)
                        u=observation[:p].count(None)
                        v=observation[p:].count(None)
                        U=k+F(sum(max(diff(i<p,i>=p,h,W,C) for h in symbols) for i in range(n)),C)
                        check("unrestricted_reveal",formula.updated_upper(U,w,g,u,v),
                              k+F(max(costs),C),(p,observation,w))

def check_blocks():
    # Compute the best achievable upper bound from direct world partitions.
    sets=[({0,1},{2},{3,4}),({0,1,2},{1,2,3},{1,2,4}),({0},{0,1},{1,2}), (set(),{0,1},{1,2,3,4})]
    for p in range(6):
        worlds=list(product((None,0,1),repeat=5))
        for w in prices:
            W,C=w.numerator,w.denominator
            scored=[(z,direct(z,p,W,C)) for z in worlds]
            init=max(v for _,v in scored)
            for blocks in sets:
                for b in range(4):
                    audits=[set().union(*pick) for r in range(b+1) for pick in combinations(blocks,r)]
                    capacity=max(map(len,audits))
                    best=init
                    for audit in audits:
                        partition={}
                        for z,cost in scored:
                            obs=tuple(z[i] for i in sorted(audit))
                            partition[obs]=max(partition.get(obs,cost),cost)
                        best=min(best,min(partition.values()))
                    for K in (-best-1,-best,-best+1,-init,0,1):
                        U=F(init+K,C)
                        check("block_capacity",formula.budget_can_succeed(U,w,capacity),best+K<0,(p,w,b,K))
                        need=next((m for m in range(100) if init+K-m*W<0),None)
                        check("strict_quota",formula.minimum_favorable(U,w),need,(w,U))

def check_feedback():
    # One common static action per time. Exact range by Cartesian completion.
    options=list(product((0,1),(0,1),(0,1),range(3),(None,0,1)))
    for pair in product(options,repeat=2):
        for w in [F(3,2),F(5)]:
            W,C=w.numerator,w.denominator
            def span(arm,cut):
                worlds=product(*[(x,) if z<=cut else (None,0,1) for s,r,t,z,x in pair])
                v=[sum(diff(pair[i][arm],pair[i][0],obs[i],W,C) for i in range(2)) for obs in worlds]
                return F(max(v)-min(v),C),F(max(v),C)
            base,mid,end=span(1,0),span(1,1),span(2,1)
            S,A,B,H,E=zip(*pair)
            V,U=formula.changes([a-s for a,s in zip(A,S)],[b-s for b,s in zip(B,S)],H,E,w)
            check('width_terms',V,(mid[0]-base[0],end[0]-mid[0]),(pair,w))
            check('upper_terms',(U[0],U[1]+U[2]),(mid[1]-base[1],end[1]-mid[1]),(pair,w))
    for z in [2,3]:
        x,y=formula.changes([-1]+[0]*(z-1),[-1]+[1]*(z-1),[1]+[2]*(z-1),[1]+[None]*(z-1),3)
        check("width_example",(3+sum(x),1+sum(y)),(3,0) if z==2 else (6,2),z)

def witnesses():
    for kn,bound,threshold in [(True,-1,F(2,3)),(False,0,F(1,2))]:
        check("mask_example",formula.envelope(3,10,-11,3,F(1,2),known=kn)[1],bound,kn)
        check("threshold_example",formula.breakdown(3,10,-11,3,known=kn),threshold,kn)
    for j,pair in [(0,(-4,-4)),(1,(-7,8))]:
        check("conditioning_example",formula.conditional(5,1,0,3,0,((0,0,0),(1,j,0)),known=True),pair,j)
    for w in prices:
        for a,e in product((0,1),repeat=2):
            z=1-a
            check("recode",F(raw_cost(a,e,w.numerator,w.denominator),w.denominator),
                  e+(w-1)*(e*(1-z)+(1-e)*z/(w-1)),(w,a,e))

if __name__=="__main__":
    check_endpoints()
    check_disclosures()
    check_blocks()
    check_feedback()
    witnesses()
    print(json.dumps(dict(status="PASS",total=sum(count.values()),checks=dict(count),
          inputs="Synthetic states only. No observations or replay outputs.",
          domains=dict(endpoints="P+Q <= 7",disclosures="P+Q <= 5",
                       capacity="5 times; 4 families; budgets 0..3",
                       feedback="2 times, all common static actions, nested statuses, three states",
                       prices=list(map(str,prices)))),indent=2))

