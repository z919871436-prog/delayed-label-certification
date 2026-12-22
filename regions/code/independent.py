"""Second computation via Cholesky, support functions and endpoint losses. No other scripts imported."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
import csv,gzip,sys,json,hashlib,math
home=Path(__file__).resolve().parents[1]
dst=Path(sys.argv[1]) if len(sys.argv)>1 else home/'data'
def chol(A,b):
    L=np.linalg.cholesky(A)
    return np.linalg.solve(L.T,np.linalg.solve(L,b))
def grad(X,Y,w):
    return np.mean(X*(expit(X.dot(w))-Y)[:,None],axis=0)+w/50
def independent(X,Y,old,W,new):
    n=len(Y)
    gram=lambda d:np.einsum('ij,ik,i->jk',X,X,d/n)+np.identity(5)/50
    p=expit(X.dot(old))
    t=old-chol(gram(p*(1-p)),grad(X,Y,old))
    res=[]
    base=math.sqrt(5)/1000000
    for w,eps in [(t,base),(new,base),(new,.0001),(new,.001)]:
        a=grad(X,Y,w)
        R=50*(math.sqrt(a@a)+eps)
        bound=np.sqrt((X*X).sum(1))*R+abs(X.dot(w))
        z=np.exp(-bound)
        mats=[np.eye(5)/50,gram(z/(1+z)**2)]
        s=W.dot(w)
        offset=R*np.sqrt((W*W).sum(1))
        res.append([s-offset,s+offset])
        for Mat in mats:
            L=np.linalg.cholesky(Mat)
            Z=np.linalg.solve(L,W.T)
            q=np.linalg.solve(L,a)
            y=s-(q@Z)/2
            rad=np.sqrt((.25*(q@q)+eps*R)*(Z*Z).sum(0))
            res.append([y-rad,y+rad])
    return np.array(res)
def results(task):
    with np.load(home/'inputs'/(task+'.npz')) as f:
        block=f['block']
        for m in ['RF','HGB','MLP','MLP600']:
            X=f[m+'X'];yc=f[m+'cal'];n=len(yc)
            static=f[m+'S'];qt=float(f[m+'Q'])
            for seed in ['4101','4102','4103']:
                for r in [8,12]:
                    name=m+seed
                    old=f[name+'w'+str(r-4)];new=f[name+'w'+str(r)]
                    status=f[name+'state'+str(r)]
                    y=np.r_[yc,status]
                    scores=np.empty((12,2,len(block)))
                    for j in range(48):
                        active=np.where((block>=4*j-33)&(block<4*j-1)&(status>=0))[0]
                        ix=np.r_[np.arange(n),n+active]
                        assert min(y[ix])>=0
                        use=np.where(block//4==j)[0]
                        scores[:,:,use]=independent(X[ix],y[ix],old[j],X[n+use],new[j])
                    before=(X[n:]*old[block//4]).sum(1)
                    after=(X[n:]*new[block//4]).sum(1)
                    for kind,q in [('B',.8),('Q',qt)]:
                        S=(static>=q).astype(int)
                        def endpoint(action):
                            delta=action-S
                            yes=delta*4
                            no=-delta
                            return np.select([status==-2,status==-1,status==0],[np.maximum(yes,no),0,yes],default=no)
                        first=endpoint(before>=logit(q))
                        last=endpoint(after>=logit(q))
                        peak=np.maximum(endpoint(scores[:,0]-1e-10>=logit(q)),endpoint(scores[:,1]+1e-10>=logit(q)))
                        excess=peak-first
                        for w in range(12):
                            mask=block//16==w
                            u0,u1=first[mask].sum(),last[mask].sum()
                            def both(a):return [a[:,mask&(status==-2)].sum(1),a[:,mask&(status!=-2)].sum(1)]
                            vals=zip(*both(excess),*both(np.maximum(excess,0)))
                            for j,v in enumerate(vals):
                                key=(task,m,seed,str(r*100//16),str(w+1),kind,'newton' if j<3 else 'fitted',
                                     ('base','base','1e-4','1e-3')[j//3],('ball','shift','curve')[j%3])
                                yield key,(u0,u1,*v)
if __name__=='__main__':
    assert __debug__
    counts={}
    with gzip.open(dst/'cases.csv.gz','rt') as z:
        ref={tuple(r[k] for k in 'task model seed rate window cut center tolerance region'.split()):
            tuple(int(r[k]) for k in 'hold U2 phi_M phi_F pos_M pos_F'.split()) for r in csv.DictReader(z)}
    assert len(ref)==41472
    for t in ['appl','tet','elec','bank','air','co2']:
        counts[t]=0
        for k,v in results(t):
            saved=ref.pop(k)
            assert v==saved,(k,v,saved)
            counts[t]+=1
        print(t,counts[t],flush=True)
    assert not ref
    report={'status':'PASS','cases':counts,'rows':sum(counts.values()),'fields':['hold','U2','phi_M','phi_F','pos_M','pos_F'],
            'cases_sha256':hashlib.sha256((dst/'cases.csv.gz').read_bytes()).hexdigest()}
    (dst/'independent.json').write_text(json.dumps(report,indent=2),encoding='utf8')
