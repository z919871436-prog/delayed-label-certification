"""Exact arithmetic for finite records. Prices and tolerances must be exact numbers.
No real observations are included. A missing tolerance means no reversal on [0,1].
"""
from fractions import Fraction as F
from math import floor, ceil

def exact(x):
    if isinstance(x,float):
        raise TypeError("Pass fractions, decimal strings or integers")
    return F(x)

def parameters(P,Q,K,w,delta):
    w,K,delta = map(exact,(w,K,delta))
    if not all(isinstance(n,int) and n>=0 for n in (P,Q)) or w<=1 or not 0<=delta<=1:
        raise ValueError("Invalid counts, price or tolerance")
    return K,w,delta

def envelope(P,Q,K,w,delta=1,*,known=False):
    """Known: P,Q are the actual scorable disagreement counts."""
    K,w,delta=parameters(P,Q,K,w,delta)
    T=min(P,Q)
    terms=(T,) if known else range(T+1)
    low=K-P-(w-1)*Q
    high=K+max(max(Q-t,(w-1)*(P-t))+w*floor(delta*t) for t in terms)
    return low,high

def breakdown(P,Q,K,w,*,known=False):
    K,w,_=parameters(P,Q,K,w,0)
    T=min(P,Q)
    if envelope(P,Q,K,w,0,known=known)[1]>=0:
        return F(0)
    if envelope(P,Q,K,w,1,known=known)[1]<0:
        return None
    ts=(T,) if known else range(1,T+1)
    best=F(1)
    for t in ts:
        m=ceil(-(K+max(Q-t,(w-1)*(P-t)))/w)
        if m<=t:
            best=min(best,F(m,t))
    return best

def conditional(P,Q,K,w,delta,revealed,*,known=False):
    """Original counts P,Q and K. Two triples give (#valid,#errors,#absent)
    for each of the two groups since the original information set was fixed.
    Return None if no completion is consistent with the disclosures and order.
    """
    K,w,delta=parameters(P,Q,K,w,delta)
    (a,c,u),(b,e,v)=revealed
    if not all(isinstance(n,int) and n>=0 for n in (a,c,u,b,e,v)) or not (
        c<=a and e<=b and a+u<=P and b+v<=Q and (not known or u+v==0)):
        raise ValueError("Inconsistent disclosure counts")
    left=right=None
    for d in ([P] if known else range(a,P-u+1)):
        for s in ([Q] if known else range(b,Q-v+1)):
            it=c+d-a
            jt=e+s-b
            if d*s==0:
                i,j=it,e
            else:
                if F(c,d)-F(jt,s)>delta:
                    continue
                def I(j):
                    return min(it,floor(d*(F(j,s)+delta)))
                def J(i):
                    return max(e,ceil(s*(F(i,d)-delta)))
                if d<=s:
                    j=J(c)
                    i=I(j)
                else:
                    i=I(jt)
                    j=J(i)
            l=K+s-d+w*(c-jt)
            h=K+s-d+w*(i-j)
            left=l if left is None else min(l,left)
            right=h if right is None else max(h,right)
    return None if left is None else (left,right)

def updated_upper(U,w,g,u,v):
    w=exact(w)
    return exact(U)-w*g-(w-1)*u-v

def minimum_favorable(U,w):
    return max(0,floor(exact(U)/exact(w))+1)

def budget_can_succeed(U,w,capacity):
    return exact(w)*capacity>exact(U)

def changes(before,after,stage,state,w):
    """Entries of before and after: +1 for new-only, -1 for static-only, else 0.
    stage 0 already known, 1 newly known, 2 still unknown. state None if absent.
    Returns width terms, then upper endpoint terms. No ordering imposed.
    """
    w=exact(w)
    def cap(q):
        return max(-q,(w-1)*q)
    def score(q,e):
        return 0 if e is None else q*(w*e-1)
    a=b=c=d=f=0
    for r,t,z,e in zip(before,after,stage,state):
        if z==1:
            a-=w*abs(r)
            c-=cap(r)-score(r,e)
        if z==2:
            b+=w*(abs(t)-abs(r))
            f+=cap(t)-cap(r)
        else:
            d+=score(t,e)-score(r,e)
    return (a,b),(c,d,f)

