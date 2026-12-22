from fitplus import np,pd,Path,root,seeds,names,models,lock,cache,R,json
from scipy.special import logit
import gzip,csv
ids='task model mech seed window rate price cut known'.split()
metrics='B1 B2 width_info width_action U1 U2 upper_info upper_seen upper_hidden'.split()
def parts(ar,n,h,idx,r,w,c,kn,seed):
    m=ar[str(seed)+'m'][idx]; rank=ar[h+'r'][idx]
    A=ar[n+h+str(r-4)][idx];B=ar[n+h+str(r)][idx]
    th=float(ar[n+'Q']) if c=='Q' else 1-1/w
    s=ar[n+'S'][idx]>=th; a=A>=th; b=B>=th
    e=ar[n+'E'][idx]; F=rank<r; J=F&(rank>=r-4)
    M=(~F)&(m if kn else True)
    cold=a.astype(int)-s; cnew=b.astype(int)-s
    z=(w*e-1)*m; u=lambda q:np.maximum(-q,(w-1)*q)
    old=u(cold);new=u(cnew)
    B1=int(w*np.sum((M|(J&m if kn else J))&(s!=a)))
    B2=int(w*np.sum(M&(s!=b)))
    U1=int((cold*z)[F&~J].sum()+old[M|(J&m if kn else J)].sum())
    U2=int((cnew*z)[F].sum()+new[M].sum())
    WI=-int(w*np.sum((J&m if kn else J)&(s!=a)))
    E=int((z*cold)[J].sum()-old[J&m if kn else J].sum())
    V=int((z*(cnew-cold))[F].sum())
    counts=[int(v.sum()) for v in [M&~s&~a&b,M&~s&a&~b,M&s&~a&b,M&s&a&~b]]
    x,y,z1,k=counts
    AH=(w-1)*(x-y)+k-z1
    WA=w*(x-y+k-z1)
    assert (new[M]-old[M]).sum()==AH
    assert np.array_equal((new<=old)[M],((a==b)|(b==s))[M])
    assert B2-B1==WI+WA and U2-U1==E+V+AH
    assert E<=0 and WI<=0
    D0=int((cold*z).sum());D1=int((cnew*z).sum())
    assert U1-B1<=D0<=U1 and U1+E-B1-WI<=D0<=U1+E and U2-B2<=D1<=U2
    dis=logit(A)-logit(th)
    density=[int(t.sum()) for t in [M,M&~s,M&s,M&(abs(dis)<=.1),M&(abs(dis)<=.25),M&~s&~a&(abs(dis)<=.1),M&s&a&(abs(dis)<=.1),M&~s&~a,M&s&a]]
    return [B1,B2,WI,WA,U1,U2,E,V,AH,D0,D1,U1+E,*counts,*density]
def run():
    lock()
    cols=ids+metrics+' delta1 delta2 hold n001 n010 n101 n110 M S0 S1 near10 near25 near10_001 near10_110 eligible001 eligible110'.split()
    with gzip.open(R/'records.csv.gz','wt',newline='',compresslevel=3) as file:
        writer=csv.writer(file);writer.writerow(cols)
        for k in names:
            print(k,flush=True)
            with np.load(cache/(k+'.npz')) as f:ar=dict(f)
            for seed in seeds:
                for mech in ['U','B']:
                    h=str(seed)+mech
                    for t in range(12):
                        idx=np.flatnonzero(ar['block']//16==t)
                        for n in models+['MLP600']:
                            for r in [4,8,12,16]:
                                for w in [2,3,5,10]:
                                    for c in ['B','Q']:
                                        for kn in [0,1]:
                                            writer.writerow([k,n,mech,seed,t+1,r*100//16,w,c,kn]+parts(ar,n,h,idx,r,w,c,kn,seed))
    d=pd.read_csv(R/'records.csv.gz')
    old=pd.read_csv(root/'results/paths.csv.gz').query("policy=='D'")
    scores=pd.read_csv(root/'results/scores.csv.gz').query("policy=='D'")
    a=d.merge(old,on=ids,validate='1:1',suffixes=('','_ref'))
    assert len(a)==82944
    for col in metrics:assert (a[col]==a[col+'_ref']).all(),col
    for j in [1,2]:
        u=scores[ids+['delta']].copy();u['rate']+=25*(2-j)
        v=a.merge(u,on=ids,validate='1:1')
        assert len(v)==len(a) and (v.delta==v['delta'+str(j)]).all()
    assert len(d)==110592
    Path('qa/grid.json').write_text(json.dumps(dict(original_matches=len(a),computed=len(d),new_mlp=len(d)-len(a),metrics=metrics+['delta1','delta2'],status='PASS'),indent=2))
if __name__=='__main__':run()
