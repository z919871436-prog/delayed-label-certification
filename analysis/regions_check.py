"""Reconstruct the locked 150-epoch Newton comparison without training.
Float probes generate candidate witnesses. rigorous.py must verify them.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import numpy as np, pandas as pd
from scipy.special import expit, logit
import json
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent/'regions'
PKG=BASE.parent
def cases():
    assert __debug__
    f=ROOT/'data/cases.csv.gz'
    assert f.is_file()
    t=pd.read_csv(f).query("hold<0 and model!='MLP600' and region=='curve' and center=='newton' and tolerance=='base'").copy()
    assert len(t)==584 and (t.U2<0).sum()==503 and (t.U_signed<0).sum()==475
    return t
@lru_cache(1)
def inputs(task):
    with np.load(ROOT/'inputs'/(task+'.npz')) as src: return dict(src)
def case_id(a):
    return '_'.join(str(x) for x in [a.task,a.model,a.seed,a.rate,a.window,a.cut])
def segments(a):
    src=inputs(a.task)
    name=a.model+str(a.seed)
    b=src['block']
    r=int(a.rate*16//100)
    p=.8 if a.cut=='B' else float(src[a.model+'Q'])
    s=(src[a.model+'S']>=p).astype(int)
    v=src[name+'state'+str(r)].astype(int)
    assert np.array_equal(v!=-2,src[str(a.seed)+'rank']<r)
    d=np.where(v==-2,4-5*s,np.where(v<0,0,4-5*v))
    y0=src[a.model+'cal']
    x0=src[a.model+'X'][:len(y0)]
    x=src[a.model+'X'][len(y0):]
    for j in range(4*(a.window-1),4*a.window):
        i=b//4==j
        allowed=(b>=4*j-33)&(b<=4*j-2)&(v>=0)
        yield (np.vstack((x0,x[allowed])),np.r_[y0,v[allowed]],src[name+'w'+str(r-4)][j],
               src[name+'w'+str(r)][j],x[i],d[i],s[i],p)
def region(seg):
    X,y,w0,w2,W,d,S,p=seg
    c=logit(p)
    eps=np.sqrt(5)*1e-6
    n=len(y)
    m=.02
    reg=m*np.eye(5)
    q=expit(X@w0)
    v=w0-np.linalg.solve(reg+X.T@(X*(q*(1-q))[:,None])/n,X.T@(q-y)/n+m*w0)
    g=X.T@(expit(X@v)-y)/n+m*v
    R=(np.linalg.norm(g)+eps)/m
    t=np.abs(X@v)+np.linalg.norm(X,axis=1)*R
    C=reg+X.T@(X*(expit(t)*expit(-t))[:,None])/n
    mu=np.linalg.eigvalsh(C)[0]
    assert mu>=m-1e-14
    vals=[int(d@((W@w>=c).astype(int)-S)) for w in (w0,w2)]
    for A in [reg,mu*np.eye(5),C]:
        inv=np.linalg.inv(A)
        z=v-inv@g/2
        r2=g@inv@g/4+eps*R
        T=np.linalg.cholesky(inv)*np.sqrt(r2)
        mid=W@z-c
        V=W@T
        rad=np.linalg.norm(V,axis=1)
        bad=np.where(d>0,mid+rad+1e-10>=0,mid-rad-1e-10>=0)
        vals.append(int(d@(bad.astype(int)-S)))
    assert vals[2]>=vals[3]>=vals[4]>=vals[1]
    return np.array(vals),z,T,mid,V,rad,d,S,mu
def probe(res):
    vals,z,T,mid,V,rad,d,S,mu=res
    active=(d!=0)&(mid+rad>=0)&(mid-rad<0)
    n=int(active.sum())
    # Feasible points inside the ball. No choice based on unreleased outcomes.
    dirs=np.vstack((np.eye(5),-np.eye(5),V[active],-V[active]))
    dirs=dirs/np.linalg.norm(dirs,axis=1)[:,None]
    Y=np.vstack([np.zeros((1,5)),dirs*(1-1.e-7)])
    scores=d@((V@Y.T+mid[:,None]>=0).astype(int)-S[:,None])
    theta=z+T@Y[scores.argmax()]
    return n,int(scores.max()),theta.tolist()
def main():
    assert __debug__
    results=[]
    pts={}
    for a in cases().itertuples():
        ident=case_id(a)
        res=[region(seg) for seg in segments(a)]
        v=sum(t[0] for t in res)
        assert (v[[0,1,4]]==[a.hold,a.U2,a.U_signed]).all()
        r=dict(case=ident,task=a.task,cut=a.cut,rate=a.rate,**dict(zip(['hold','U2','shift','scalar','local'],v)),min_mu=min(t[-1] for t in res))
        if a.U_signed>=0 and a.U2<0:
            probes=[probe(t) for t in res]
            pts[ident]=[t[2] for t in probes]
            r.update(movable=sum(t[0] for t in probes),lower=sum(t[1] for t in probes))
            print(ident,'row',v[4],'moves',[t[0] for t in probes],'feasible',r['lower'],'segments',[(t[0][4],p[1]) for t,p in zip(res,probes)],flush=True)
        results.append(r)
    df=pd.DataFrame(results)
    print((df[['U2','shift','scalar','local']]<0).sum())
    assert (df['shift']<0).sum()==415
    df.to_csv(BASE/'scalar_584.csv',index=False)
    (BASE/'witness_candidates.json').write_text(json.dumps(pts,indent=1),encoding='utf8')
if __name__=='__main__': main()
