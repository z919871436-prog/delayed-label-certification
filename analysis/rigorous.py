"""Outward ball arithmetic on exact binary inputs, no optimization of a predictive model.
Requires python-flint. 'python -B rigorous.py [focus|all] [jobs]'. 
Joint verification uses only explicit directions (in original coordinates)
and disjoint pairs with half-integral dual weights. No trust in search solvers.
"""
from regions_check import *
from flint import arb as B, arb_mat as Mat, ctx
import multiprocessing as mp,sys,time
ctx.prec=128
eps=B(5).sqrt()/1000000
m=B(1)/50
I=Mat(np.eye(5).tolist())
def col(x):return Mat(len(x),1,x.tolist())
def inner(x,y):return (x.transpose()*y)[0,0]
def length(x):return inner(x,x).sqrt()
def mean(X,y,p,v):return X.transpose()*(p-y)/B(X.nrows())+v*m
def gram(X,w):
    return X.transpose()*Mat([[a*b for a in row] for b,row in zip(w,X.tolist())])/B(X.nrows())+I*m
def logits(X,w):return [1/(1+(-t).exp()) for t in (X*w).entries()]
def small(C):
    val,Q=np.linalg.eigh(np.array([[float(t) for t in row] for row in C.tolist()]))
    q=col(Q[:,0])
    # Sylvester's criterion below and a Rayleigh quotient above. No trust in eigh.
    lower=B(float(val[0]))-B(1)/10**13
    M=C-I*lower
    for n in range(1,6):
        assert Mat([[M[i,j] for j in range(n)] for i in range(n)]).det()>0
    upper=inner(q,C*q)/inner(q,q)
    return lower.union(upper)
def cert_region(seg):
    X,y,w0,w2,W,d,S,p=seg
    x=Mat(X.tolist())
    n=len(y)
    y=col(y); v0=col(w0); wfit=col(w2)
    q=logits(x,v0)
    hess=gram(x,[u*(1-u) for u in q])
    v=v0-hess.solve(mean(x,y,Mat(n,1,q),v0))
    g=mean(x,y,Mat(n,1,logits(x,v)),v)
    R=(length(g)+eps)/m
    al=[abs(t)+sum(u*u for u in row).sqrt()*R for t,row in zip((x*v).entries(),x.tolist())]
    C=gram(x,[1/(2+a.exp()+(-a).exp()) for a in al])
    fit_g=mean(x,y,Mat(n,1,logits(x,wfit)),wfit)
    assert length(fit_g)<eps
    R2=(length(fit_g)+eps)/m
    a2=[abs(t)+sum(u*u for u in row).sqrt()*R2 for t,row in zip((x*wfit).entries(),x.tolist())]
    C2=gram(x,[1/(2+a.exp()+(-a).exp()) for a in a2])
    return g,v,R,C,fit_g,wfit,R2,C2
def decide(x):
    if x>=0:return 1
    if x<0:return 0
    raise ArithmeticError('indeterminate sign '+str(x))
def check_segment(seg,proof,idx):
    X,y,w0,w2,W,d,S,p=seg
    g,v,R,C,fg,wfit,R2,C2=cert_region(seg)
    gn=length(fg)
    F=Mat(W.tolist())
    c=(B(p)/(1-B(p))).log()
    if p==.8: c=c.union(B(4).log())
    def loss(bits):return int(d@(np.array(bits,dtype=int)-S))
    def score_at(x):return loss([decide(a-c) for a in (F*x).entries()])
    old=score_at(col(w0)); end=score_at(col(w2))
    D2=C2.inv()
    z2=wfit-D2*fg/B(2)
    r22=inner(fg,D2*fg)/4+eps*R2
    mids=[x-c for x in (F*z2).entries()]
    rads=[(r22*sum(x*y for x,y in zip(a,b))).sqrt() for a,b in zip(F.tolist(),(F*D2).tolist())]
    fit_bound=loss([decide(x+r if k>0 else x-r) for k,x,r in zip(d,mids,rads)])
    assert fit_bound>=end
    vals=[old,end]
    for A in [I*m,I*small(C),C]:
        D=A.inv()
        z=v-(D*g)/B(2)
        r2=inner(g,D*g)/4+eps*R
        mid=[x-c for x in (F*z).entries()]
        V=F*D
        rad=[(r2*sum(x*y for x,y in zip(a,b))).sqrt() for a,b in zip(F.tolist(),V.tolist())]
        lo=[x-y for x,y in zip(mid,rad)]
        hi=[x+y for x,y in zip(mid,rad)]
        bits=[decide(u if k>0 else l) for k,l,u in zip(d,lo,hi)]
        vals.append(loss(bits))
    # Compare both raw endpoints of every local interval to the decision threshold.
    min_dist=min(float(abs(x).lower()) for x in lo+hi)
    assert min_dist>0
    assert vals[2]>=vals[3]>=vals[4]>=end
    info={'fitted_bound':fit_bound,'old':old,'end':end,'shift':vals[2],'scalar':vals[3],'local':vals[4],
          'min_distance':min_dist,'fit_gradient':float(gn.upper()),'rows':len(d)}
    if proof is not None:
        pt=col(np.asarray(proof['pts'][idx]))
        slack=r2-inner(pt-z,C*(pt-z))
        assert slack>0
        lower=score_at(pt)
        charge=np.zeros(len(d),dtype=int)
        gap2=0
        for a,b,k in proof['pairs'][idx]:
            assert a!=b and k>0 and isinstance(k,int)
            sa,sb=int(np.sign(d[a])),int(np.sign(d[b]))
            for j in [a,b]:
                assert lo[j]<0 and hi[j]>0 and d[j]!=0
                charge[j]+=k
            # Signed caps e_i.y >= q_i on the unit ball, close strict caps for this test.
            # If q_i+q_j>0 and e_i.e_j < q_i q_j - sin_i sin_j, the caps are disjoint.
            qa=-sa*mid[a]/rad[a];qb=-sb*mid[b]/rad[b]
            cos=(sa*sb)*r2*sum(F[a,t]*V[b,t] for t in range(5))/(rad[a]*rad[b])
            assert qa+qb>0
            assert cos<qa*qb-((1-qa*qa)*(1-qb*qb)).sqrt()
            gap2+=k
        assert (charge<=2*abs(d)).all()
        upper=vals[-1]-(gap2+1)//2
        assert lower<=upper
        info.update(lower=lower,upper=upper,twice_packing=gap2,slack=float(slack.lower()),n_pairs=len(proof['pairs'][idx]))
    return info
def run(arg):
    a,proof=arg
    details=[check_segment(seg,proof,j) for j,seg in enumerate(segments(a))]
    row={'case':case_id(a)}
    for k in details[0]:
        f=min if k in ['min_distance','slack'] else max if k=='fit_gradient' else sum
        row[k]=f(u[k] for u in details)
    assert [row[k] for k in ['old','end','local']]==[a.hold,a.U2,a.U_signed]
    if proof is not None:
        assert row['lower']==proof['lb'] and row['upper']<=proof['ub']
        assert (row['lower']>=0) or (row['upper']<0)
    return row,details
if __name__=='__main__':
    from types import SimpleNamespace
    mode=sys.argv[1] if len(sys.argv)>1 else 'focus'
    assert mode in ('focus','all')
    jobs=int(sys.argv[2]) if len(sys.argv)>2 else 3
    assert __debug__
    proofs=json.loads((BASE/'certificates.json').read_text())
    rows,sub=[],[]
    tasks=[]
    for a in cases().to_dict('records'):
        a=SimpleNamespace(**a)
        joint=a.U_signed>=0 and a.U2<0
        if not joint and a.U_signed!=-1 and mode=='focus': continue
        assert joint==(case_id(a) in proofs)
        tasks.append((a,proofs.get(case_id(a))))
    t0=time.monotonic()
    with mp.Pool(jobs) as pool:
        for j,(row,details) in enumerate(pool.imap(run,tasks)):
            rows.append(row)
            sub.extend(dict(case=row['case'],part=k+1,**u) for k,u in enumerate(details))
            if (j+1)%20==0:print(j+1,round(time.monotonic()-t0,1),flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==(584 if mode=='all' else 52)
    assert df.lower.notna().sum()==28 and df.local.eq(-1).sum()==24
    comp=df.merge(pd.read_csv(BASE/'scalar_584.csv'),on='case',validate='1:1',suffixes=('','_float'))
    assert len(comp)==len(df)
    frozen=pd.read_csv(ROOT/'data/cases.csv.gz').query("hold<0 and model!='MLP600' and region=='curve' and center=='fitted' and tolerance=='base'")
    ref={case_id(a):a.U_signed for a in frozen.itertuples()}
    assert (df['case'].map(ref)==df.fitted_bound).all()
    for name in ['shift','scalar','local']: assert (comp[name]==comp[name+'_float']).all()
    df.to_csv(BASE/('arb_'+mode+'.csv'),index=False)
    pd.DataFrame(sub).to_csv(BASE/('segments_'+mode+'.csv'),index=False)
    print(len(df),df.rows.sum(),df.min_distance.min(),df.fit_gradient.max(),(df.lower>=0).sum(),(df.upper<0).sum())
