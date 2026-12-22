"""Final comparison, restricted to the previously locked public audit. Never optimizes a model."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from numpy.linalg import solve,norm
import csv,gzip,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/'inputs'
M=.02
TOL=[np.sqrt(5)*1e-6,1e-4,1e-3]
PAD=1e-10
def check():
    assert __debug__
    assert all((INPUT/(t+'.npz')).exists() for t in ('tet','appl','co2','air','elec','bank'))
def bands(X,y,v,W,eps):
    # Only a centre, its current training data, the audit features, and a fixed tolerance.
    g=X.T@(expit(X@v)-y)/len(X)+M*v
    G=norm(g)
    R=(G+eps)/M
    a=np.abs(X@v)+norm(X,axis=1)*R
    wt=expit(a)*expit(-a)
    C=M*np.eye(5)+X.T@(X*wt[:,None])/len(X)
    sol=solve(C,g)
    z=v-sol/2
    rho=np.sqrt(.25*(g@sol)+eps*R)
    L=norm(W,axis=1)
    mid=np.vstack((W@v,W@(v-g/(2*M)),W@z))
    rad=np.vstack((R*L,(G+2*eps)/(2*M)*L,rho*np.sqrt((W*solve(C,W.T).T).sum(1))))
    low,high=mid-rad-PAD,mid+rad+PAD
    assert np.min(np.diff(low,axis=0))>=-1e-10 and np.max(np.diff(high,axis=0))<=1e-10
    assert abs(G/(2*M)+(G+2*eps)/(2*M)-R)<1e-12
    return low,high,(G,R,rho),C,g
def step(X,y,x):
    p=expit(X@x)
    H=M*np.eye(5)+X.T@(X*(p*(1-p))[:,None])/len(X)
    return x-solve(H,X.T@(p-y)/len(X)+M*x)
def group(z,part):
    return z[:,part].sum(1)
def run(task,out,log,counts):
    with np.load(INPUT/(task+'.npz')) as io:
        a={k:io[k] for k in io.files}
    b=a['block']
    for model in ['RF','HGB','MLP','MLP600']:
        full=a[model+'X']
        yc=a[model+'cal'];n=len(yc)
        base=full[:n];xx=full[n:]
        for seed in ('4101','4102','4103'):
            tag=model+seed
            for r,rate in [(8,50),(12,75)]:
                state=a[tag+'state'+str(r)]
                F=state!=-2
                assert np.array_equal(F,a[seed+'rank']<r)
                w1=a[tag+'w'+str(r-4)]
                w2=a[tag+'w'+str(r)]
                l=np.empty((4,3,len(b)))
                h=l.copy()
                original=np.empty(len(b));final=original.copy()
                for j in range(48):
                    idx=(b//4==j)
                    allowed=(b>=4*j-33)&(b<=4*j-2)&(state>=0)
                    X=np.vstack((base,xx[allowed]))
                    y=np.r_[yc,state[allowed]]
                    W=xx[idx]
                    v=step(X,y,w1[j])
                    original[idx]=W@w1[j]
                    V=[v,w2[j],w2[j],w2[j]]
                    ref=W@w2[j];final[idx]=ref
                    glog=[]
                    for k,eps in enumerate([TOL[0],*TOL]):
                        lo,hi,stats,C,g=bands(X,y,V[k],W,eps)
                        l[k][:,idx]=lo
                        h[k][:,idx]=hi
                        d=w2[j]-V[k]
                        assert np.all(lo<=ref+1e-10) and np.all(hi>=ref-1e-10)
                        assert d@C@d+g@d<=eps*stats[1]+1e-11
                        if k==1:
                            assert abs(g).max()<=1e-6 and stats[0]<=TOL[0]
                        if k>=2:
                            assert (lo<=l[k-1][:,idx]+1e-10).all() and (hi>=h[k-1][:,idx]-1e-10).all()
                        glog.extend(stats)
                    counts['rows']+=len(W)
                    counts['segments']+=1
                    log.writerow([task,model,seed,rate,j//4+1,j%4,len(X),len(W),*glog])
                for cut,p in [('B',.8),('Q',float(a[model+'Q']))]:
                    c=logit(p)
                    s=(a[model+'S']>=p).astype(int)
                    old=(original>=c).astype(int);new=(final>=c).astype(int)
                    assert (old==(expit(original)>=p)).all() and (new==(expit(final)>=p)).all()
                    coef=np.where(F,np.where(state<0,0,4-5*state),4-5*s).astype(int)
                    # Separately price the most adverse action and its positive part.
                    adverse=np.where(coef>0,h>=c,l>=c)
                    price=coef*(adverse.astype(int)-old)
                    assert (price>=coef*(new-old)).all()
                    assert (np.diff(price,axis=1)<=0).all()
                    assert (np.diff(price[1:],axis=0)>=0).all()
                    for win in range(12):
                        ids=b//16==win
                        held=int(np.dot(coef[ids],old[ids]-s[ids]))
                        end=int(np.dot(coef[ids],new[ids]-s[ids]))
                        for k,eps in enumerate([TOL[0],*TOL]):
                            q=price[k];pos=q.clip(min=0)
                            u,v=group(q,ids&~F),group(q,ids&F)
                            up,vp=group(pos,ids&~F),group(pos,ids&F)
                            for i,t in enumerate(['ball','shift','curve']):
                                out.writerow([task,model,seed,rate,win+1,cut,'newton' if not k else 'fitted',
                                              ['base','base','1e-4','1e-3'][k],eps,t,held,end,
                                              u[i],v[i],up[i],vp[i],held+up[i]+vp[i],held+u[i]+v[i]])
if __name__=='__main__':
    check()
    dst=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'data'
    dst.mkdir(exist_ok=True,parents=True)
    counter=dict(segments=0,rows=0)
    with gzip.open(dst/'cases.csv.gz','xt',newline='') as f,gzip.open(dst/'segments.csv.gz','xt',newline='') as g:
        out=csv.writer(f);log=csv.writer(g)
        out.writerow('task model seed rate window cut center tolerance eps region hold U2 phi_M phi_F pos_M pos_F U_harm U_signed'.split())
        log.writerow('task model seed rate window part training rows'.split()+[a+'_'+b for a in ['newton','fitted','e4','e3'] for b in ['G','R','rho']])
        for task in ['tet','appl','co2','air','elec','bank']:
            print(task,flush=True)
            run(task,out,log,counter)
    assert counter['segments']==6912
    print(counter)
