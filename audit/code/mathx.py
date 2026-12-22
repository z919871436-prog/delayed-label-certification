from fractions import Fraction as F
from collections import deque
import numpy as np
from functools import lru_cache
def capacity(weights,intervals,b):
    # Half-open intervals. Remove contained intervals, then prefix DP by last selected.
    ps=[0]
    for x in weights:
        assert x>=0
        ps.append(ps[-1]+int(x))
    L=[];R=[]
    for l,r in sorted(intervals,key=lambda t:(t[0],-t[1])):
        assert 0<=l<r<len(ps)
        if not R or r>R[-1]:L.append(l);R.append(r)
    prev=[0]*len(L);ans=[0]
    for _ in range(b):
        cur=[];p=0;best=0;q=deque()
        for j,(l,r) in enumerate(zip(L,R)):
            if j:
                val=prev[j-1]-ps[R[j-1]]
                while q and q[-1][1]<=val:q.pop()
                q.append((j-1,val))
            while p<j and R[p]<=l:
                best=max(best,prev[p]);p+=1
            while q and q[0][0]<p:q.popleft()
            v=best+ps[r]-ps[l]
            if q:v=max(v,ps[r]+q[0][1])
            cur.append(v)
        prev=cur;ans.append(max(cur,default=0))
    return ans
@lru_cache(200000)
def ordered(P,Q,K,w,known):
    T=min(P,Q)
    U=K+Q+(w-1)*P
    W=K+(max(Q-P,(w-1)*(P-Q)) if known else max(Q,(w-1)*P))
    best=None if U<0 else F(0) if W>=0 else F(1)
    x=y=W
    if T:
        for t in ([T] if known else range(1,T+1)):
            base=K+max(Q-t,(w-1)*(P-t))
            x=max(x,base+w*(t//10));y=max(y,base+w*(t//4))
            if W<0<=U:
                m=(-base+w-1)//w
                if m<=t and m*best.denominator<t*best.numerator:best=F(m,t)
    for h,delta in zip([W,x,y],[F(0),F(1,10),F(1,4)]):
        assert (h<0)==(best is None or best>delta)
    return W,x,y,'inf' if best is None else str(best)
def cond(P,Q,K,w,reveal,known):
    # delta=0. Enumerate the rectangles vectorially, retaining original group counts.
    (a,c,u),(b,e,v)=reveal
    if a+b+u+v==0:return ordered(P,Q,K,w,known)[0]
    if a+b+u+v==P+Q:
        return None if a*b and c*b>e*a else K+b-a+w*(c-e)
    if known or P==0 or Q==0:
        d=P-u;s=Q-v;imax=c+d-a;jmax=e+s-b
        if not d*s:return K+s-d+w*(imax-e)
        if c*s>jmax*d:return None
        if d<=s:
            j=max(e,(c*s+d-1)//d);i=min(imax,d*j//s)
        else:
            i=min(imax,d*jmax//s);j=max(e,(s*i+d-1)//d)
        return K+s-d+w*(i-j)
    d=np.arange(a,P-u+1,dtype=np.int64)[:,None]
    s=np.arange(b,Q-v+1,dtype=np.int64)[None,:]
    imax=c+d-a;jmax=e+s-b
    D=np.maximum(d,1);S=np.maximum(s,1)
    j1=np.maximum(e,(c*s+D-1)//D)
    i2=np.minimum(imax,d*jmax//S)
    gain=np.where(d<=s,np.minimum(imax,d*j1//S)-j1,i2-np.maximum(e,(s*i2+D-1)//D))
    gain=np.where(d*s==0,imax-e,gain)
    h=(K+s-d+w*gain)[c*s<=jmax*d]
    return int(h.max()) if h.size else None
