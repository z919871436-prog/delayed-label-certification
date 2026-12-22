from fit import np,cache,names,models,seeds,R,lock
from mathx import ordered,cond,capacity,F
import csv,gzip
class Out:
    def __init__(self,key,cols):
        self.f=gzip.open(R/(key+'.csv.gz'),'wt',encoding='ascii',newline='',compresslevel=3)
        self.c=csv.writer(self.f); self.c.writerow(('task model mech seed window rate price cut '+cols).split())
    def add(self,row):self.c.writerow(row)
def cap(r,w):return np.maximum(-r,(w-1)*r)
def price(r,e,m,w):return r*(w*e-1)*m
def audit(key,w,kn,P,Q,K,L,U,truth,valid,blocks,monthly):
    # monthly columns positive valid, positive error, absent, negative valid, negative error, absent
    common=monthly[:,[0,2,3,5]].sum(axis=1)
    C=capacity(common,[(i,i+2) for i in range(15)],8)
    hist=np.zeros(6,dtype=int)
    left=common.copy(); previous=None;which=-1
    undec=L<=0<=U and L!=U
    allowed=True
    for j in range(9):
        if j:
            which=int(np.argmax(left[:-1]+left[1:]))
            if left[which]+left[which+1]==0:which=-1
            else:
                hist+=monthly[which:which+2].sum(axis=0)
                left[which:which+2]=0
                monthly[which:which+2]=0
        a,c,u,b,e,v=map(int,hist)
        assert a+b+u+v<=C[j]
        new=K+b-a+w*(c-e)
        pl=P-a-u;ql=Q-b-v
        wrong=ordered(pl,ql,new,w,kn)[0]
        unrestricted=new+ql+(w-1)*pl
        assert unrestricted==U-w*(a-c+e)-(w-1)*u-v
        exact=cond(P,Q,K,w,((a,c,u),(b,e,v)),kn)
        if exact is not None:
            assert allowed and (previous is None or exact<=previous) and exact<=unrestricted
            if valid:assert exact>=truth
        else:assert not valid;allowed=False
        if j==0:assert exact==wrong
        if undec and w*C[j]<=U:assert unrestricted>=0
        assert truth<=unrestricted
        previous=exact
        audits.add([*key,kn,j,C[j],which,a,c,u,b,e,v,int(undec),int(w*C[j]<=U),int(valid),int(truth<0),truth,unrestricted,exact,wrong])
def score(key,policy,w,r,F0,e,m,bl):
    z=price(r,e,m,w);delta=int(z.sum());K=int(z[F0].sum())
    p=(r==1)&~F0;q=(r==-1)&~F0
    P,Q,d,s,i,j=[int(x.sum()) for x in (p,q,p&m,q&m,p&m&e,q&m&e)]
    assert delta==K+s-d+w*(i-j)
    both=d*s>0
    raw=F(i,d)-F(j,s) if both else None
    viol=max(F(0),raw) if both else F(0)
    full=int((r*(w*e-1)).sum())
    pall,qall=[int((a&~(F0&m)).sum()) for a in (r==1,r==-1)]
    Uall=K+qall+(w-1)*pall
    assert full<=Uall
    for kn,pp,qq in [(1,d,s),(0,P,Q)]:
        L=K-pp-(w-1)*qq;U=K+qq+(w-1)*pp
        assert L<=delta<=U
        nc=bc=None
        if policy=='C':
            nc=int(((r==-1)&((F0&m)|(~F0 & (m if kn else True)))).sum())
            bc=int(((r==-1)&F0&m&e).sum())
            assert U==nc-w*bc and pp==0
        out.add([*key,policy,kn,len(e),int(m.sum()),int(F0.sum()),int((m&F0).sum()),K,pp,qq,delta,L,U,full,Uall,nc,bc])
        if policy!='D':continue
        W,X,Y,thr=ordered(pp,qq,K,w,kn)
        for upper,t in ((W,F(0)),(X,F(1,10)),(Y,F(1,4))):
            assert upper<=U and (viol>t or upper>=delta)
        ords.add([*key,kn,K,pp,qq,d,s,i,j,delta,U,W,X,Y,thr,raw,viol,int(both),int(viol==0),K+s-d])
        if key[5]==50:
            vals=[p&m,p&m&e,p&~m,q&m,q&m&e,q&~m]
            monthly=np.stack([np.bincount(bl[x],minlength=16) for x in vals],axis=1)
            if kn:monthly[:,[2,5]]=0
            audit(key,w,kn,pp,qq,K,L,U,delta,viol==0,bl,monthly)
def path(key,policy,w,r,r2,F1,F2,e,m):
    assert not np.any(F1&~F2)
    z=price(r,e,m,w);z2=price(r2,e,m,w)
    for kn in [1,0]:
        mask=m if kn else True;h=abs(r)*mask;h2=abs(r2)*mask
        u=cap(r,w)*mask;u2=cap(r2,w)*mask
        add=F2&~F1;rem=~F2
        a=-w*h[add].sum();b=w*(h2[rem].sum()-h[rem].sum())
        c=(z[add]-u[add]).sum();d=(z2[F2]-z[F2]).sum();f=(u2[rem]-u[rem]).sum()
        A=w*h[~F1].sum();B=w*h2[rem].sum()
        U=z[F1].sum()+u[~F1].sum();V=z2[F2].sum()+u2[rem].sum()
        assert B-A==a+b and V-U==c+d+f and a<=0 and c<=0
        if policy=='T':assert b==d==f==0
        paths.add([*key,policy,kn,A,B,a,b,U,V,c,d,f])
def main(k):
    print(k,flush=True)
    with np.load(cache/(k+'.npz')) as fp:ar=dict(fp)
    for t in range(12):
        ids=np.flatnonzero(ar['block']//16==t)
        bl=ar['block'][ids]%16
        for seed in seeds:
            m=ar[str(seed)+'m'][ids]
            for mech in ['U','B']:
                h=str(seed)+mech
                rr=ar[h+'r'][ids]
                for w in [2,3,5,10]:
                    for mode in ['Q','B']:
                        for j in (0,4,8,12,16):
                            now=rr<j
                            if j==0:prev={}
                            for model in models:
                                v=float(ar[model+'Q']) if mode=='Q' else 1-1/w
                                S=(ar[model+'S'][ids]>=v).astype(int);e=ar[model+'E'][ids]
                                D=(ar[model+h+str(j)][ids]>=v).astype(int)
                                T=(ar[model+'T'][ids]>=v).astype(int)
                                key=[k,model,mech,seed,t+1,j*100//16,w,mode]
                                if not j:assert np.array_equal(S,D)
                                for policy,r in [('D',D-S),('T',T-S),('C',D*S-S)]:
                                    score(key,policy,w,r,now,e,m,bl)
                                    if policy!='C':
                                        if j:path(key,policy,w,prev[model,policy],r,last,now,e,m)
                                        prev[model,policy]=r
                                if model=='RF':base=S;err=e
                                else:
                                    truth=((D*(w*e-1)-base*(w*err-1))*m).sum()
                                    joint=D*base*m*w*(e.astype(int)-err.astype(int))
                                    dis=((D*(1-base)*(w*e-1)-base*(1-D)*(w*err-1))*m).sum()
                                    assert truth==dis+joint.sum()
                                    extra.add([*key,int((D*base*m).sum()),int(((joint!=0)&~now).sum()),truth,dis,joint.sum(),joint[~now].sum()])
                            last=now
if __name__=='__main__':
    lock()
    out=Out('scores','policy known n valid queried seen K P Q delta L U full Uall nC bC')
    ords=Out('frontiers','known K P Q d s i j delta U W W10 W25 star diff violation both valid_order A')
    audits=Out('audit','known budget cap chose a c u b e v undec stop valid_order gain delta unordered exact reset')
    paths=Out('paths','policy known B1 B2 width_info width_action U1 U2 upper_info upper_seen upper_hidden')
    extra=Out('predictor_change','joint hidden_flip delta ignore joint_delta hidden_delta')
    for k in names:main(k)
    for f in [out,ords,audits,paths,extra]:f.f.close()
