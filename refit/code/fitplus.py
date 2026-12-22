from pathlib import Path
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np,pandas as pd, io,zipfile,hashlib,json,warnings
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier,MLPRegressor
from scipy.special import expit
from threadpoolctl import threadpool_limits
names=['tet','appl','co2','air','elec','bank']
seeds=[4101,4102,4103]
models=['RF','HGB','MLP']
R=Path('data')
root=Path('../audit')
cache=Path('work')
def lock():
    for k,(s,v) in json.loads((root/'inputs.json').read_bytes()).items():
        assert hashlib.sha256((root/'raw'/(k+'.zip')).read_bytes()).hexdigest()==v
def read(k):
    z=zipfile.ZipFile(root/'raw'/(k+'.zip'))
    if k in ('air','bank'):
        z=zipfile.ZipFile(io.BytesIO(z.read('bank-additional.zip' if k=='bank' else z.namelist()[0])))
    def csv(name,**kw):return pd.read_csv(z.open(name),**kw)
    if k=='co2':
        t=pd.concat([csv(a,index_col=0) for a in z.namelist()]).reset_index(drop=True)
        t['date']=pd.to_datetime(t.date,format='mixed')
        t=t.sort_values('date',kind='stable')
        a=len(t);t=t.drop_duplicates('date');target='CO2';cols=['Temperature','Humidity','Light'];date=t.date
    elif k=='tet':
        t=csv(z.namelist()[0]);a=len(t)
        date=pd.to_datetime(t.DateTime,format='mixed',dayfirst=False)
        target=t.columns[6];cols=list(t.columns[1:6])+list(t.columns[7:])
    elif k=='appl':
        t=csv(z.namelist()[0]);a=len(t)
        target='Appliances';cols=list(t.columns[3:21]);date=pd.to_datetime(t.date)
    elif k=='air':
        t=csv(next(j for j in z.namelist() if 'Aotizhongxin' in j and '__MAC' not in j))
        a=len(t);target='PM2.5';cols='PM10 SO2 NO2 CO O3 TEMP PRES DEWP RAIN WSPM'.split()
        date=pd.to_datetime(t[['year','month','day','hour']])
    elif k=='elec':
        t=csv('electricity.csv');a=len(t)
        cols=['nswprice','nswdemand','vicprice','vicdemand','transfer']
        x=t[cols].shift().assign(day=t.day,period=t.period).iloc[1:]
        return x.to_numpy(float),(t['class'].iloc[1:]=='UP').to_numpy(int),a,'class',list(x)
    else:
        t=csv('bank-additional/bank-additional-full.csv',sep=';');a=len(t);n=a//2
        x=t.drop(columns=['y','duration'])
        for c in x.select_dtypes(exclude='number'):
            x[c]=pd.Categorical(x[c],categories=sorted(x[c].iloc[:n].unique()))
        x=pd.get_dummies(x,dtype=float)
        return x.to_numpy(float),(t.y=='yes').to_numpy(int),a,'y',list(x)
    assert date.is_monotonic_increasing and date.is_unique
    theta=(date.dt.hour+date.dt.minute/60+date.dt.second/3600)*np.pi/12
    x=t[cols].assign(sin=np.sin(theta),cos=np.cos(theta))
    ok=x.notna().all(axis=1)&t[target].notna()
    return x[ok].to_numpy(float),t[target][ok].to_numpy(float),a,target,list(x)
def standard(x,y):
    sd=y.std(axis=0); return (x-y.mean(axis=0))/np.where(sd<1.e-9,1.,sd)
def solve(X,y):
    # Newton steps with backtracking for mean BCE + 0.01 * sum(theta**2)
    w=np.zeros(X.shape[1])
    def loss(t):
        z=X@t;return np.mean(np.logaddexp(0,z)-y*z)+0.01*t@t
    for _ in range(35):
        p=expit(X@w)
        g=X.T@(p-y)/len(y)+.02*w
        if abs(g).max()<1.e-9:break
        H=(X.T*(p*(1-p)))@X/len(y)+.02*np.eye(len(w))
        s=np.linalg.solve(H,g)
        f=loss(w);a=1.
        while loss(w-a*s)>f+1e-14 and a>1.e-6:a*=.5
        w-=a*s
    assert abs(X.T@(expit(X@w)-y)/len(y)+.02*w).max()<1.e-6
    return w
def roll(X,y,block,mask,revealed,w):
    # X and y begin with the calibration sample. Access only past released evaluation labels.
    cal=np.arange(len(y)-len(block));offset=len(cal)
    out=np.empty(len(block));hist=[];ws=[]
    for b in range(0,192,4):
        use=np.where(mask&revealed&(block>=b-33)&(block<=b-2))[0]
        if len(use):
            assert block[use].max()<=b-2
            ids=np.r_[cal,use+offset]
            v=solve(X[ids],y[ids])
        else:v=w
        row=(block>=b)&(block<b+4)
        out[row]=expit(X[np.where(row)[0]+offset]@v)
        hist.append(len(use));ws.append(v.copy())
    return out,hist,np.array(ws)
def run(k):
    X,y,raw,target,cols=read(k)
    n=len(y);a,b,c=n//2,n*6//10,n*7//10
    assert np.isfinite(X).all() and np.isfinite(y).all()
    task=k in ('bank','elec')
    std=standard(X,X[:a])
    assert n>=15000 and (not task or len(np.unique(y[:a]))==2)
    ids=np.arange(n-c)
    block=np.concatenate([np.repeat(i*16+j,len(bb)) for i,seg in enumerate(np.array_split(ids,12)) for j,bb in enumerate(np.array_split(seg,16))])
    arr=dict(block=block)
    counts=np.bincount(block)
    spec=[(RandomForestRegressor,RandomForestClassifier,dict(n_estimators=100,min_samples_leaf=20,n_jobs=1)),
          (HistGradientBoostingRegressor,HistGradientBoostingClassifier,dict(max_iter=100,max_leaf_nodes=15,early_stopping=False)),
          (MLPRegressor,MLPClassifier,dict(hidden_layer_sizes=(32,16),max_iter=150,early_stopping=False))]
    tau=None;meta=[];ext={};curves={}
    spec.append((MLPRegressor,MLPClassifier,dict(hidden_layer_sizes=(32,16),max_iter=600,early_stopping=False)))
    for model,(reg,clf,kw) in zip(models+['MLP600'],spec):
        print(k,model,flush=True)
        xm=std if model.startswith('MLP') else X
        Y=y[:a];scale=model.startswith('MLP') and not task
        f=(clf if task else reg)(random_state=20261221,**kw)
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter('always')
            f.fit(xm[:a],(Y-Y.mean())/Y.std() if scale else Y)
        if model.startswith("MLP"):
            curves[model]=np.array(f.loss_curve_)
            if model=='MLP600':
                assert np.array_equal(curves['MLP'],curves[model][:len(curves['MLP'])])
        pred=f.predict_proba(xm[a:])[:,1] if task else f.predict(xm[a:])
        if scale:pred=pred*Y.std()+Y.mean()
        if task:
            error=(pred>=.5)!=y[a:];dev=np.abs(pred-.5)
        else:
            if model=='RF':tau=np.quantile(abs(pred[:b-a]-y[a:b]),.80)
            error=np.abs(pred-y[a:])>tau;dev=np.abs(pred-Y.mean())
        feat=np.c_[pred,np.sqrt(np.mean(std[a:]**2,axis=1)),np.max(abs(std[a:]),axis=1),dev][b-a:]
        q=np.clip(standard(feat,feat[:c-b]),-8,8)
        q=np.c_[np.ones(len(q)),q]; success=1-error[b-a:].astype(int)
        r=c-b
        w=solve(q[:r],success[:r]);wr=solve(q[r//2:r],success[r//2:r])
        score=expit(q@w)
        e=error[c-a:];arr[model+'E']=e;arr[model+'S']=score[r:];arr[model+'T']=expit(q[r:]@wr)
        cutoff=np.quantile(score[:r],.20);arr[model+'Q']=cutoff
        m=dict(task=k,model=model,raw=raw,n=n,target=target,features=len(cols),training=a,tolerance_n=b-a,calibration=r,test=n-c,tau=tau,Q=cutoff,
               cal_err=error[b-a:c-a].mean(),test_err=e.mean(),min_err=min(p.mean() for p in np.array_split(e,12)),max_err=max(p.mean() for p in np.array_split(e,12)),
               brier_s=np.mean((score[r:]-success[r:])**2),warnings=' | '.join(sorted(set(str(x.message) for x in notes))))
        ext[model+'X']=q;ext[model+'Y']=success;ext[model+'w']=w
        if model.startswith('MLP'):
            m.update(steps=f.n_iter_,final_objective=f.loss_curve_[-1],best_objective=f.best_loss_,limit=kw['max_iter'])
        meta.append(m)
        for seed in seeds:
            gen=np.random.default_rng([seed,names.index(k)])
            mask=gen.random(len(block))<.85;arr[str(seed)+'m']=mask
            g=gen.gumbel(size=(12,16))
            rates=np.bincount(block,weights=arr['RFE'])/counts
            for mech in ['U','B']:
                priority=g-(4 if mech=='B' else 0)*rates.reshape(12,16)
                ranks=(-priority).argsort(axis=1,kind='stable').argsort(axis=1,kind='stable').ravel()[block]
                h=str(seed)+mech
                arr[h+'r']=ranks
                for j in [0,4,8,12,16]:
                    if j in (0,16) and mech=='B':
                        arr[model+h+str(j)]=arr[model+str(seed)+'U'+str(j)];continue
                    out,history,ww=roll(q,success,block,mask,ranks<j,w)
                    arr[model+h+str(j)]=out;ext[model+h+str(j)]=ww
                    if j==0:assert np.max(abs(out-score[r:]))<1e-12
    with np.load(root/'cache'/(k+'.npz')) as baseline:
        assert len(baseline.files)==112
        for key in baseline.files:assert np.array_equal(baseline[key],arr[key]),key
    for key,val in curves.items():ext[key+'curve']=val
    np.savez_compressed(cache/(k+'.npz'),**arr)
    np.savez_compressed(cache/(k+'_param.npz'),**ext)
    pd.DataFrame(meta).to_csv(R/(k+'_fit.csv'),index=False)
    return dict(task=k,original_arrays=112,loss_prefix=len(curves['MLP']),steps_600=len(curves['MLP600']),same_score=bool(np.array_equal(arr['MLPS'],arr['MLP600S'])))
if __name__=='__main__':
    lock()
    R.mkdir(exist_ok=True);cache.mkdir(exist_ok=True)
    with threadpool_limits(1):
        res=[run(name) for name in names]
    pd.concat([pd.read_csv(R/(k+'_fit.csv')) for k in names]).to_csv(R/'fits.csv',index=False)
    Path('qa/fit.json').write_text(json.dumps(res,indent=2))
    print(res)
