"""Only read fixed public logs. Trace from saved scores and logged statuses, no fitting."""
from regions_check import *
from fractions import Fraction as F
from itertools import combinations
import math,zipfile
PUB=BASE.parent/'audit'
TASKS=['tet','appl','co2','air','elec','bank']
KEY=['task','model','seed','window','cut','rate']
M=math.lcm(16,13,9,5)
def schedule():
    out=[]
    for a in [4,8,12]:
        for ell in [0,3,7,11]:
            count=np.zeros(ell+1,dtype=int)
            hit=np.zeros((ell+1,16-ell),dtype=int)
            for ids in combinations(range(16),a):
                k=sum(i<ell for i in ids)
                count[k]+=1
                for i in ids:
                    if i>=ell:hit[k,i-ell]+=1
            tot=math.comb(16,a)
            margin=F(0);freq=F(0);joint=F(0);var=F(0)
            assert sum(count)==tot
            for k,b in enumerate(count.tolist()):
                assert b==math.comb(ell,k)*math.comb(16-ell,a-k) if k<=a else b==0
                if not b:continue
                p=F(a-k,16-ell)
                assert all(F(int(i),b)==p for i in hit[k])
                margin+=F(b,tot)*max(3*p-1,0)
                freq+=F(b,tot)*(3*p>1)
                joint+=F(b,tot)*p*(3*p>1)
                var+=F(b,tot)*(p-F(a,16))**2
            assert var==F(a,16)*(1-F(a,16))*F(ell,(16-ell)*15)
            naive=freq*(3*F(a,16)-1)
            cov=joint-freq*F(a,16)
            assert margin==naive+3*cov
            if a==4 and ell==11:assert (margin,naive,cov)==(F(41,364),-F(19,208),F(99,1456))
            out.append(dict(q=a,ell=ell,schedules=tot,margin=margin,naive=naive,cov=cov,switch=freq,prob_var=var))
    pd.DataFrame(out).to_csv(BASE/'quota_exact.csv',index=False)
def read(n):
    return pd.read_csv(PUB/'results'/(n+'.csv.gz'),low_memory=False)
def public_data():
    data=[]
    trace=[]
    hashes={}
    for task in TASKS:
        f=PUB/'cache'/(task+'.npz')
        hashes[task]=sha256(f.read_bytes()).hexdigest()
        with np.load(f) as x:arr=dict(x)
        src=inputs(task);b=arr['block']
        assert np.array_equal(b,src['block'])
        assert np.array_equal(b,np.concatenate([np.full(len(part),i*16+j) for i,t in enumerate(np.array_split(np.arange(len(b)),12)) for j,part in enumerate(np.array_split(t,16))]))
        for seed in [4101,4102,4103]:
            m=arr[str(seed)+'m'].astype(int)
            rank=arr[str(seed)+'Ur']
            assert np.array_equal(rank,src[str(seed)+'rank'])
            blockrank=rank[np.unique(b,return_index=True)[1]]
            assert (blockrank[b]==rank).all()
            assert (np.sort(blockrank.reshape(-1,16),axis=1)==np.arange(16)).all()
            for model in ['RF','HGB','MLP']:
                tag=model+str(seed)
                error=arr[model+'E'].astype(int)
                assert (arr[model+'S']==src[model+'S']).all()
                for q in (8,12):
                    state=np.where(rank>=q,-2,np.where(m==0,-1,1-error))
                    assert (state==src[tag+'state'+str(q)]).all()
                for cut,p in [('B',.8),('Q',float(src[model+'Q']))]:
                    s=(arr[model+'S']>=p).astype(int)
                    acts={q:(arr[tag+'U'+str(q)]>=p).astype(int) for q in (4,8,12)}
                    for q,ac in acts.items():
                        X=src[model+'X'][-len(b):]
                        wp=src[tag+'w'+str(q)][b//4]
                        assert ((np.sum(X*wp,axis=1)>=logit(p))==ac).all()
                    for win in range(12):
                        i=np.flatnonzero(b//16==win)
                        bl=b[i]%16
                        rr=blockrank[16*win:16*(win+1)]
                        for q in (8,12):
                            meta=dict(task=task,model=model,seed=seed,window=win+1,cut=cut,rate=q*100//16)
                            row=dict(**meta,n=len(i))
                            keep=(task,model,seed,win+1,q,cut)==('elec','HGB',4101,4,12,'B')
                            if keep:
                                # Elec2 loses row 1 to lagging. Positions in original CSV are 1-based excluding header.
                                raw=PUB/'raw/elec.zip'
                                assert sha256(raw.read_bytes()).hexdigest()==json.loads((PUB/'inputs.json').read_bytes())['elec'][1]
                                with zipfile.ZipFile(raw) as z:df=pd.read_csv(z.open('electricity.csv'))
                                offset=(len(df)-1)*7//10
                                assert len(df)-1-offset==len(b)
                                orig=i+offset+2
                                trace=pd.DataFrame(dict(source_row=orig,lag_row=orig-1,block=bl+1,rank=rank[i]+1,
                                      m=m[i],error=error[i],S=s[i],a1=acts[8][i],a2=acts[12][i],
                                      score1=arr[tag+'U8'][i],score2=arr[tag+'U12'][i],
                                      target_up=(df['class'].to_numpy()[orig-1]=='UP').astype(int)))
                            for key,k,r in [('start',q-4,q-4),('middle',q-4,q),('end',q,q)]:
                                h=acts[k][i]-s[i]
                                realized=h*m[i]*(5*error[i]-1)
                                worst=np.maximum(4*h,-h)
                                Z=worst-realized
                                assert (Z>=0).all()
                                returned=rank[i]<r
                                U=np.where(returned,realized,worst)
                                # Segments start at 0,4,8,12. The intervening block is not available.
                                prob=np.array([(r-int((rr[:ell]<r).sum()))*(M//(16-ell)) for ell in [0,3,7,11]])[bl//4]
                                A=int((Z*(r*M//16)-M*worst).sum())
                                H=int((Z*(prob-r*M//16)).sum())
                                E=int((Z*(returned.astype(int)*M-prob)).sum())
                                assert A+H+E==-int(U.sum())*M
                                row.update({key:int(U.sum()),key+'_A':A,key+'_H':H,key+'_E':E})
                                if keep:trace['U_'+key]=U
                                if key=='start':row['delta1']=int(realized.sum())
                                if key=='end':
                                    row.update(delta2=int(realized.sum()),K2=int(realized[returned].sum()),
                                               P2=int(((h==1)&~returned).sum()),Q2=int(((h==-1)&~returned).sum()))
                                    if q==8:
                                        weights=np.bincount(bl[~returned&(h!=0)],minlength=16)
                                        N1=max(int(sum(weights[j:j+2])) for j in range(15))
                                        N2=max(int(weights[list({j,j+1,k0,k0+1})].sum()) for j,k0 in combinations(range(15),2))
                                        row.update(N1=N1,N2=N2)
                            data.append(row)
    (BASE/'cache_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf8')
    x=pd.DataFrame(data)
    assert len(x)==2592
    trace.to_csv(BASE/'trace_elec.csv',index=False)
    print('Elec2 trace',trace[['U_start','U_middle','U_end']].sum().tolist())
    return x
def summarize(x):
    cond="policy=='D' and mech=='U' and price==5 and known==0"
    s=read('scores').query(cond)
    p=read('paths').query(cond)
    x=x.merge(p[KEY+['U1','U2','upper_info']],on=KEY,validate='1:1').merge(s[KEY+['K','P','Q','L','U','delta']],on=KEY,validate='1:1')
    t=s[KEY+['delta']].rename(columns={'delta':'prev'}).copy()
    t['rate']+=25
    x=x.merge(t,on=KEY,validate='1:1')
    assert len(x)==2592 and (x.start==x.U1).all() and (x.middle==x.start+x.upper_info).all()
    assert (x.end==x.U2).all() and (x.end==x.U).all()
    for a,b in [('K','K2'),('P','P2'),('Q','Q2'),('delta','delta2'),('prev','delta1')]:
        assert (x[a]==x[b]).all()
    x['help']=x.middle<x.start
    x['rev']=x.help&(x.end>x.start)
    x['loss1']=(x.start<0)&(x.end>=0)
    x['lossh']=(x.middle<0)&(x.end>=0)
    x['lowerloss']=x.delta2<x.delta1
    x['cross1']=x.rev&x.loss1
    x['crossh']=x.rev&x.lossh
    x['rise']=x.end>x.start
    x['save']=x.delta2<0
    x['cert']=x.end<0
    assert (x['cert']<=x['save']).all()
    x.to_csv(BASE/'paired_2592.csv',index=False)
    fields='start middle end'.split()
    hist=[]
    for (rate,cut),r in x.groupby(['rate','cut']):
        for which in fields:
            b=r[[which+'_'+c for c in 'AHE']].mean().values/M
            hist.append(dict(rate=rate,cut=cut,step=which,N=len(r),margin=-r[which].mean(),A=b[0],H=b[1],E=b[2]))
    hist=pd.DataFrame(hist)
    hist.to_csv(BASE/'design_account.csv',index=False)
    print(hist.round(4).to_string(index=False))
    main=x.query("rate==50 and cut=='B'").copy()
    nxt=x.query("rate==75 and cut=='B'").copy()
    print(nxt[nxt.loss1&nxt.lowerloss][KEY+fields+['delta1','delta2']])
    assert len(nxt[nxt.loss1&nxt.lowerloss])==3 and len(nxt[nxt.loss1&nxt.lowerloss&nxt.help])==2
    def group(u):
        v=u[u.save];f=v[v.end>=0]
        return dict(pairs=len(u),**{k:int(u[k].sum()) for k in 'save cert help rev rise loss1 lossh cross1 crossh'.split()},
            K=v.K.mean(),fourP=4*v.P.mean(),Q=v.Q.mean(),U=v.U.mean(),
            miss=len(f),K_ge0=int((f.K>=0).sum()),dropP=int((f.K+f.Q<0).sum()),dropQ=int((f.K+4*f.P<0).sum()),
            both=int(((f.K+f.Q<0)&(f.K+4*f.P<0)).sum()),P_larger=int((4*f.P>f.Q).sum()),
            P_smaller=int((4*f.P<f.Q).sum()),P_tie=int((4*f.P==f.Q).sum()))
    tab=pd.DataFrame([dict(task=task,**group(main[main.task==task])) for task in TASKS]+[dict(task='all',**group(main))])
    print(tab.round(3).to_string(index=False))
    tab.to_csv(BASE/'task_table.csv',index=False)
    a=read('audit').query('known==0 and budget in [1,2,4,8]')
    idx=KEY+['mech','price']
    budget=a.merge(read('scores').query("policy=='D' and known==0 and rate==50")[idx+['L','U','P','Q']],on=idx,validate='m:1')
    assert len(budget)==len(a) and ((budget.stop==1)==(budget.cap*budget.price<=budget.U)).all()
    singles=budget.query('budget==1')[idx+['cap']].rename(columns={'cap':'first'})
    budget=budget.merge(singles,on=idx,validate='m:1')
    budget['cheap']=(np.minimum(budget['first']*budget.budget,budget.P+budget.Q)*budget.price<=budget.U)
    assert (budget.cheap<=budget.stop).all()
    bb=budget.query("price==5 and mech=='U' and cut=='B'")
    m=bb.query('budget==2').merge(main[KEY+['N1','N2']],on=KEY,validate='1:1')
    assert len(m)==648 and (m.N1==m['first']).all() and (m.N2==m.cap).all()
    extra=m.query('undec==1 and stop==1 and not cheap')
    assert len(extra)==19 and (extra.delta<0).all()
    extra.to_csv(BASE/'extra_19.csv',index=False)
    record=[]
    for name,u in [('main',bb),('pooled',budget)]:
        for k,v in u[u.undec==1].groupby('budget'):
            for label,part in [('original',v),('strict',v[v.L<0])]:
                record.append(dict(slice=name,budget=k,definition=label,N=len(part),touch=int((part.L==0).sum()),cheap=int(part.cheap.sum()),exact=int(part.stop.sum()),
                     extra=int((part.stop-part.cheap.astype(int)).sum()),extra_saved=int(((part.stop==1)&~part.cheap&(part.delta<0)).sum()),excluded_saved=int((part.gain*part.stop).sum()),greedy_certified=int((part.unordered<0).sum())))
    pd.DataFrame(record).to_csv(BASE/'budget.csv',index=False)
    print(pd.DataFrame(record).to_string(index=False))
if __name__=='__main__':
    assert __debug__
    assert __debug__
    schedule()
    summarize(public_data())
