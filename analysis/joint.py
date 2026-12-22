"""Find constructive lower bounds or disjoint-cap dual packings.
Only rigorous.py certifies either type. Random directions are an optimization
search in coefficient space, not a new data or return schedule draw.
"""
from regions_check import *
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
def caps(res):
    vals,z,T,mid,V,rad,d,S,mu=res
    i=np.where((d!=0)&(mid+rad>=0)&(mid-rad<0))[0]
    D=V[i]/rad[i,None]*np.sign(d[i,None])
    q=-mid[i]/rad[i]*np.sign(d[i])
    return i,D,q,abs(d[i])
def packing(res):
    i,D,q,w=caps(res)
    ang=np.arccos(np.clip(q,-1,1))
    x,y=np.where(np.triu(np.arccos(np.clip(D@D.T,-1,1))>ang[:,None]+ang[None,:]+1.e-7,k=1))
    k=len(x)
    if not k:return []
    A=coo_matrix((np.ones(2*k),(np.r_[x,y],np.tile(np.arange(k),2))),shape=(len(i),k))
    opt=linprog(-np.ones(k),A,w)
    assert opt.success
    count=np.rint(opt.x*2).astype(int)
    assert (count>=0).all() and (A@count<=2*w).all()
    return [[int(i[a]),int(i[b]),int(c)] for a,b,c in zip(x,y,count) if c]
def improve(res):
    vals,z,T,mid,V,rad,d,S,mu=res
    i,D,q,w=caps(res)
    _,best,point=probe(res)
    if not len(i) or best==vals[-1]:return point
    rng=np.random.default_rng(111)
    def score(Y):
        nonlocal best,point
        scores=d@((V@Y+mid[:,None]>=0).astype(int)-S[:,None])
        if scores.max()>best:
            best=int(scores.max())
            point=(z+T@Y[:,scores.argmax()]).tolist()
    for _ in range(10):
        dirs=rng.normal(size=(5,3000))
        dirs/=np.linalg.norm(dirs,axis=0)
        score(dirs*(1-1.e-7))
    # Chords parallel to the mean feature direction. Enumerate crossings along each chord.
    if best<vals[-1]:
        u=(D*np.sign(d[i,None])).mean(axis=0)
        u/=np.linalg.norm(u)
        den=D@u
        assert np.min(abs(den))>1.e-12
        for stage in range(6):
            v0=np.linalg.solve(T,np.array(point)-z)
            v0=v0-u*(v0@u)
            P=rng.normal(size=(5,4000))
            P-=np.outer(u,u@P)
            P/=np.linalg.norm(P,axis=0)
            if stage==0:P*=rng.uniform(0,1,size=P.shape[1])
            else:P=P*(.5**stage)*rng.uniform(0,1,size=P.shape[1])+v0[:,None]
            P=P[:,np.linalg.norm(P,axis=0)<1-1.e-7]
            ends=np.sqrt(1-1.e-8-(P*P).sum(0))
            cuts=(q[:,None]-D@P)/den[:,None]
            order=cuts.argsort(axis=0)
            xs=np.vstack((-ends,np.clip(np.take_along_axis(cuts,order,axis=0),-ends,ends),ends))
            change=(np.sign(den)*w)[order]
            inc=np.vstack((np.zeros(len(ends)),np.cumsum(change,axis=0)))
            inc[np.diff(xs,axis=0)<1.e-10]=-1.e12
            steps=np.take_along_axis((xs[1:]+xs[:-1])/2,inc.argmax(0)[None,:],axis=0)
            score(P+u[:,None]*steps)
    return point
if __name__=='__main__':
    raw=json.loads((BASE/'witness_candidates.json').read_text())
    out={}
    for a in cases().query('U2<0 & U_signed>=0').itertuples():
        ident=case_id(a)
        res=[region(seg) for seg in segments(a)]
        pts=raw[ident]
        pairs=[packing(t) for t in res]
        gap2=sum(k for seg in pairs for x,y,k in seg)
        ub=a.U_signed-(gap2+1)//2
        def evaluate():
            return int(sum(seg[5]@((seg[4]@x>=logit(seg[7])).astype(int)-seg[6]) for x,seg in zip(pts,segments(a))))
        if evaluate()<0:pts=[improve(t) for t in res]
        lb=evaluate()
        print(ident,lb,ub,flush=True)
        assert lb<=ub
        out[ident]=dict(pts=pts,pairs=pairs,lb=lb,ub=int(ub))
    (BASE/'certificates.json').write_text(json.dumps(out,indent=1),encoding='utf8')
