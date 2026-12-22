from fitplus import np,pd,expit,root,names,models,cache,R,lock,seeds,json,Path,threadpool_limits
from scipy.special import logit
from numpy.linalg import norm,solve
import gzip,csv
mu2=.02
def grad(X,y,t):
    return X.T@(expit(X@t)-y)/len(X)+mu2*t
def hess(X,t):
    z=expit(X@t)
    return X.T@(X*(z*(1-z))[:,None])/len(X)+mu2*np.eye(X.shape[1])
def dual(W,H):
    return np.sqrt(np.maximum(0,(W*solve(H,W.T).T).sum(axis=1)))
# Called without candidate fitted parameters or any off-schedule outcomes.
def predict(x,y,X,Y,t,W):
    g=grad(X,Y,t);gh=grad(x,y,t)
    tol=np.sqrt(len(t))*1e-6
    k=len(X)-len(x)
    resid=grad(X[-k:],Y[-k:],t)*k/len(X) if k else 0*t
    assert norm(gh*len(x)/len(X)+resid-g)<1e-10
    H=hess(x,t);H2=hess(X,t)
    r=(norm(g)+tol)/mu2
    rj=norm(resid)/mu2
    lin=solve(H,-g)
    step=solve(H2,-g)
    v=t+step
    gv=grad(X,Y,v)
    rv=(norm(gv)+tol)/mu2
    # A lower curvature matrix over the full residual ball, not H at its centre.
    a=np.abs(X@v)+norm(X,axis=1)*rv
    c=expit(a)*expit(-a)
    C=X.T@(X*c[:,None])/len(X)+mu2*np.eye(len(t))
    y0=solve(C,gv)
    b=v-y0/2;rho=np.sqrt(max(0,gv@y0/4+tol*rv))
    L=norm(W,axis=1)
    s=W@t
    bands={'global':(s,L*r),'newton_ball':(W@v,L*rv),'curvature':(W@b,dual(W,C)*rho)}
    return bands,(r,rj,norm(lin),norm(step),rv,rho,norm(g),norm(gh)),H,lin,step
def safe_cut(margin,L,inc,U):
    if U>=0:return ('',0)
    w=np.where(margin<0,inc,-inc)
    mask=w>0
    if w[mask].sum()<-U:return ('inf',1)
    q=np.abs(margin[mask])/L[mask];order=np.argsort(q)
    t=q[order][np.flatnonzero(np.cumsum(w[mask][order])>=-U)[0]]
    # At the threshold, upward crossings are active, downward crossings are not.
    use=(q<t)|((q==t)&(margin[mask]<0))
    return (float(t),int(w[mask][use].sum()<-U))
def bound(a,s,seen,inc,F,c,center,rad):
    # Exact first-order loss coefficient for a binary decision on each row.
    # Tiny symmetric padding enlarges the sets near floating-point ties.
    high=center+rad+1e-10;low=center-rad-1e-10
    must=low>=c;may=high>=c
    pick=np.where(inc>0,may,must).astype(int)
    row=inc*(pick-a)
    return int(row[~F].sum()),int(row[F].sum()),int(row[~F].clip(min=0).sum()),int(row[F].clip(min=0).sum())
def process(k,ws,bs):
    with np.load(cache/(k+'.npz')) as f:ar=dict(f)
    with np.load(cache/(k+'_param.npz')) as f:ext=dict(f)
    bl=ar['block']
    for model in models+['MLP600']:
        X=ext[model+'X'];Y=ext[model+'Y'];ng=len(Y)-len(bl);cal=np.arange(ng)
        assert np.array_equal(Y[ng:],1-ar[model+'E'])
        for seed in seeds:
            h=str(seed)+'U';rank=ar[h+'r'];m=ar[str(seed)+'m']
            for r in [8,12]:
                w1=ext[model+h+str(r-4)];w2=ext[model+h+str(r)]
                for t in range(12):
                    idx=np.flatnonzero(bl//16==t)
                    allb={};norms=[]
                    for j in range(4*t,4*t+4):
                        pos=np.flatnonzero((bl//4)==j)
                        W=X[ng+pos]
                        fit=(bl>=4*j-33)&(bl<=4*j-2)&m
                        e1=np.flatnonzero(fit&(rank<r-4))+ng
                        new=np.flatnonzero(fit&(rank>=r-4)&(rank<r))+ng
                        old=np.r_[cal,e1];both=np.r_[old,new]
                        assert len(both)==ng+np.sum(fit&(rank<r))
                        v=w1[j];x=X[old];y=Y[old];xx=X[both];yy=Y[both]
                        pre,diag,H,lin,step=predict(x,y,xx,yy,v,W)
                        # Only the checks and retrospective diagnostic baselines access the second solution.
                        cand=w2[j];move=cand-v;actual=norm(move)
                        assert abs(grad(xx,yy,cand)).max()<=1e-6 and abs(grad(x,y,v)).max()<=1e-6
                        assert actual<=diag[0]+1e-9
                        oldscore=W@v;score=W@cand;L=norm(W,axis=1);norms.extend(L)
                        assert np.max(abs(expit(oldscore)-ar[model+h+str(r-4)][pos]))<1e-12
                        assert np.max(abs(expit(score)-ar[model+h+str(r)][pos]))<1e-12
                        mah=np.sqrt(max(0,move@H@move))
                        bands=dict(pre)
                        bands.update(actual=(oldscore,L*actual),mahal=(oldscore,dual(W,H)*mah),
                            direction=(oldscore,abs(W@move)),signed=(oldscore+W@move/2,abs(W@move)/2),lin1=(oldscore,L*norm(lin)),lin2=(oldscore,L*norm(step)),
                            old=(oldscore,L*0),observed=(score,L*0))
                        for key,(mid,rad) in bands.items():
                            if key not in ['lin1','lin2','old']:
                                assert (abs(score-mid)<=rad+1e-9).all(),(key,model,j)
                            allb.setdefault(key,[]).append(np.c_[mid,rad])
                        ws.writerow([k,model,seed,t+1,r*100//16,j%4,len(old),len(new),actual,mah,*diag,norm(cand-v-step)])
                    z={key:np.concatenate(v) for key,v in allb.items()}
                    f=rank[idx]<r
                    op=ar[model+h+str(r-4)][idx];npred=ar[model+h+str(r)][idx]
                    O=ar[model+'S'][idx]
                    for mode in ['B','Q']:
                        th=.8 if mode=='B' else float(ar[model+'Q']);c=logit(th)
                        a=(op>=th).astype(int);s=(O>=th).astype(int)
                        # No hidden labels: populate seen coefficients by querying only checked scorable indices.
                        seen=f&m[idx];known=np.zeros(len(idx),dtype=int)
                        known[seen]=5*ar[model+'E'][idx[seen]]-1
                        inc=np.where(f,known,np.where(s==0,4,-1))
                        hold=int(((a-s)*inc).sum())
                        margin=z['old'][:,0]-c
                        assert np.array_equal(margin>=0,a)
                        rad,closed=safe_cut(margin,np.array(norms),inc,hold)
                        candidate=(npred>=th).astype(int)
                        acts=inc*(candidate-a)
                        hid=int(acts[~f].sum());observed=int(acts[f].sum())
                        for label,arr in z.items():
                            if label in ['old','observed']:continue
                            hh,vv,hplus,vplus=bound(a,s,seen,inc,f,c,arr[:,0],arr[:,1])
                            if label not in ['lin1','lin2']:assert hh>=hid and vv>=observed
                            bs.writerow([k,model,seed,t+1,r*100//16,mode,label,hold,hid,observed,hold+hid+observed,
                                hh,vv,hplus,vplus,rad,closed,int(acts[~f].clip(min=0).sum()),int(acts[f].clip(min=0).sum())])
if __name__=='__main__':
    lock()
    with threadpool_limits(1), gzip.open(R/'segments.csv.gz','wt',newline='') as f,gzip.open(R/'bands.csv.gz','wt',newline='') as g:
        ws=csv.writer(f);bs=csv.writer(g)
        ws.writerow('task model seed window rate segment n1 added actual mahal global_r j_only linear_H1 linear_H2 residual_r rho g_at_old old_slack newton_error'.split())
        bs.writerow('task model seed window rate cut method hold hidden seen U2 phi_M phi_F pos_M pos_F r_safe supremum_allowed harm_M harm_F'.split())
        for k in names:
            print(k,flush=True);process(k,ws,bs)
