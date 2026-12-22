"""Reconstruct the archived split, event, budget and region tables, the two plotted data sets and key text counts.
Run without flags to verify the saved outputs. --write regenerates derived files.
No learning, optimization, data download or access outside the review bundle."""
from pathlib import Path
import sys,csv,io,json,gzip,hashlib,math
from collections import Counter,defaultdict
assert __debug__, "Checks require Python assertions"
base=Path(__file__).resolve().parents[1]
ev=base/'evidence'
root=ev/'frozen'
out=base/'source'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for folder in ['audit','refit','regions','width']:
    d=root/folder
    manifest=d/'SHA256SUMS.txt'
    hashes={p:h for h,p in [s.split('  ',1) for s in manifest.read_text(encoding='utf8').splitlines()]}
    for file in d.rglob('*'):
        if file.is_file() and file!=manifest: assert digest(file)==hashes[file.relative_to(d).as_posix()],file
def read(name):
    if '/' not in name:name='audit/results/'+name
    p=root/name
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def write(p,text):
    if '--write' in sys.argv:p.write_bytes(text.encode('utf8'))
    else:assert p.read_text(encoding='utf8')==text,p
def table(n,rows):
    text=''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in rows)
    write(out/'tables'/('table%d.tex'%n),text)
def export(name,rows):
    f=io.StringIO()
    wr=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    write(out/'figures'/(name+'.csv'),f.getvalue())
def tokey(r):return tuple(r[k] for k in 'task model seed window cut rate'.split())
def main(r):return r['price']=='5' and r['mech']=='U'
def unknown(r):return r['known']=='0'
def summ(rs,key):return sum(int(x[key]) for x in rs)
def group(rows,cols):
    d=defaultdict(list)
    for x in rows:d[tuple(x[k] for k in cols.split())].append(x)
    return d
stats={}
# Table 1. All predictors use identical splits, and identical regression tolerances.
tasks={'tet':'Tetouan','appl':'Appliances','co2':r'Office CO$_2$','air':r'Beijing PM$_{2.5}$','elec':'Elec2','bank':'Bank'}
models=list(read('models.csv'))
rows=[]
for task,title in tasks.items():
    s=[r for r in models if r['task']==task]
    assert len(s)==3 and len(group(s,'n training tolerance_n calibration test tau'))==1
    m=next(x for x in s if x['model']=='RF')
    n=int(m['n']);a,b,c=n//2,6*n//10,7*n//10
    split=[int(m[x]) for x in ('training','tolerance_n','calibration','test')]
    assert split==[a,b-a,c-b,n-c]
    rows.append([title,*[f'{x:,}' for x in [n]+split],format(float(m['tau']),',.2f') if m['tau'] else 'Class',
                 r'%.1f$\to$%.1f'%(100*float(m['cal_err']),100*float(m['test_err']))])
table(1,rows)
assert sum(int(m['test']) for m in models if m['model']=='RF')==63328
assert sum(bool(m['warnings']) for m in models)==4
assert sum(float(r['steps'])==float(r['limit']) for r in read('refit/data/fits.csv') if r['model']=='MLP600')==0
# Figure 4. Recover widths directly from total upper and lower bounds.
acc=defaultdict(Counter);scores={};audits={};n_scores=0
for r in read('scores.csv.gz'):
    n_scores+=1
    u,l,d=map(int,[r['U'],r['L'],r['delta']])
    assert l<=d<=u
    if not unknown(r):continue
    if r['rate']=='50' and r['policy']=='D':
        audits[tokey(r)+(r['mech'],r['price'])]=(l,u,d)
    if not main(r) or r['policy']=='C':continue
    a=acc[r['cut'],r['rate'],r['policy']]
    a.update({'n':1,'width':u-l,'cert':int(u<0),'better':int(d<0),'sum':u})
    scores[tokey(r)+(r['policy'],)]=(u,l,d)
assert n_scores==311040 and len(audits)==10368 and len(scores)==12960
fig4=[]
for r in read('width/data/widths.csv'):
    a=acc[r['cut'],r['rate'],r['policy']]
    assert a['n']==int(r['n'])==648 and a['cert']==int(r['cert'])
    assert abs(a['width']/648-float(r['width']))<1e-6
    fig4.append(dict(threshold={'B':'Cost','Q':'Quantile'}[r['cut']],returned=int(r['rate']),
        policy={'D':'Refitted','T':'Fixed'}[r['policy']],cases=648,width_sum=a['width'],
        mean_width='%.9f'%(a['width']/648),lower_loss=a['better'],certified=a['cert']))
export('figure4',fig4)
# Figure 5 and Table 2. Recompute events before comparing to saved aggregations.
pairs=list(read('refit/data/primary_pairs.csv'))
records={(x['version'],tokey(x)):x for x in pairs}
assert len(records)==len(pairs)==5184
fixed=0
for r in read('paths.csv.gz'):
    if r['policy']=='T':
        fixed+=1
        assert int(r['B1'])>=int(r['B2']) and int(r['U1'])>=int(r['U2'])
    elif main(r) and unknown(r) and r['rate'] in ('50','75'):
        a=records['150',tokey(r)]
        assert all(int(a[k])==int(r[k]) for k in 'U1 U2 upper_info upper_seen upper_hidden B1 B2'.split())
assert fixed==82944
stats['fixed_transitions']=fixed
def event(r):
    begin,mid,end=(int(r[k]) for k in ('U1','hold','U2'))
    x,y,z=(int(r[k]) for k in ('upper_info','upper_seen','upper_hidden'))
    assert x<=0 and begin+x==mid and mid+y+z==end
    n1,n2,n3,n4=(int(r[k]) for k in ('n001','n010','n101','n110'))
    assert z==4*(n1-n2)+n4-n3
    if r['version']=='150':
        key=tokey(r)
        for rate,u,b,d in [(r['rate'],end,'B2','delta2'),(str(int(r['rate'])-25),begin,'B1','delta1')]:
            U,L,D=scores[key[:-1]+(rate,'D')]
            assert (U,U-L,D)==(u,int(r[b]),int(r[d]))
    return dict(before=begin<0,held=mid<0,end=end<0,better=int(r['delta2'])<0,
        lost=begin<0<=end,foregone=mid<0<=end,added=mid>=0>end,evidence=mid<begin,
        reverse=mid<begin<end,rise=end>begin,wider=int(r['B2'])>int(r['B1']))
fig5=[];rows=[];events=[]
for old in read('refit/data/primary.csv'):
    v,rate,cut=(old[k] for k in ('version','rate','cut'))
    sub=group(pairs,'version rate cut')[v,rate,cut]
    assert len(sub)==648
    c=Counter();rev=Counter()
    for r in sub:
        t=event(r);c.update(t)
        if t['reverse']:rev[r['task']]+=1
    assert all(c[k]==int(old[k]) for k in c)
    width0=summ(sub,'width_info')
    width1=summ(sub,'width_action')
    assert width0+width1==summ(sub,'B2')-summ(sub,'B1')
    events.append(dict(cap=v,rate=rate,cut=cut,**c,task_reversals=dict(rev),
          width_evidence=width0/648,width_action=width1/648,mean_width_change=(width0+width1)/648))
    if v!='150':continue
    name='Cost' if cut=='B' else 'Quantile'
    def frac(n,d):return f"{c[n]}/{c[d]}"
    rows.append([str(int(rate)-25)+r'$\to$'+rate,name,frac('end','better'),frac('reverse','evidence'),
          frac('lost','before'),frac('foregone','held'),c['added']])
    sums=[summ(sub,k) for k in ['upper_info','upper_seen','upper_hidden']]
    assert sum(sums)==summ(sub,'U2')-summ(sub,'U1')
    fig5.append(dict(start=int(rate)-25,end=int(rate),threshold=name,cases=648,
          evidence=sums[0],resolved=sums[1],unresolved=sums[2],net=sum(sums)))
table(2,rows);export('figure5',fig5)
stats['events']=events
stats['illustrations']=[{k:r[k] for k in 'version task model window U1 hold U2 upper_info upper_seen upper_hidden delta1 delta2 n001 n110'.split()} for r in pairs
  if r['cut']=='B' and r['seed']=='4101' and r['rate']=='75' and
     (r['task'],r['model'],r['window']) in [('elec','HGB','4'),('tet','MLP','6')]]
assert len(stats['illustrations'])==4
# Table 3. The capacity bound and actual greedy answers are distinct.
tab=defaultdict(Counter)
for r in read('audit.csv.gz'):
    if not unknown(r):continue
    l,u,d=audits[tokey(r)+(r['mech'],r['price'])]
    undec=(l<=0<=u and l!=u)
    stop=int(r['cap'])*int(r['price'])<=u
    passed=int(r['unordered'])<0
    assert int(undec)==int(r['undec']) and int(stop)==int(r['stop']) and d==int(r['delta'])
    assert not (stop and passed)
    for pool in ['all']+([r['cut']] if main(r) else []):
        tab[pool,r['budget']].update({'undec':undec,'screen':stop and undec,
            'screen_gain':stop and undec and d<0,'pass_gain':passed and undec})
for f in ('screen_primary','screen_total'):
    for r in read(f+'.csv'):
        if unknown(r):
            c=tab[r.get('cut','all'),r['budget']]
            assert all(c[k]==int(r[k]) for k in c)
rows=[]
for k in ('1','2','4','8'):
    data=[k]
    for pool in ('B','all'):
        a=tab[pool,k]
        data.extend([f"{a[key]:,}" for key in ('screen','screen_gain','pass_gain')])
    rows.append(data)
table(3,rows)
stats['audit']={f'{k}_{b}':dict(d) for (k,b),d in tab.items()}
# Sensitivity, without applying an ordering assumption to the primary comparison.
ordrows=[r for r in read('frontiers.csv.gz') if unknown(r) and r['rate'] in ('25','50','75')]
extra=[r for r in ordrows if int(r['W'])<0<=int(r['U'])]
order=(len(ordrows),len(extra),sum(int(r['valid_order'])==0 for r in extra),sum(int(r['delta'])>=0 for r in extra))
weak=[r for r in ordrows if int(r['W'])<0]
assert order==(31104,86,15,2)
stats['all_weak']=(len(weak),sum(int(r['valid_order'])==0 for r in weak))
assert stats['all_weak']==(4659,60)
assert sum(int(r['valid_order'])==0 and int(r['delta'])>=0 for r in extra)==2
assert sum(int(r['valid_order'])==0 and int(r['U'])<0 for r in weak)==45
diff=[r for r in read('predictor_change.csv.gz') if main(r) and r['rate']=='50']
changed=(len(diff),sum(int(r['delta'])*int(r['ignore'])<0 for r in diff))
assert changed==(864,83)
stats.update(order=order,different_predictors=changed)
mathlog=json.loads((root/'audit/qa/math.json').read_text(encoding='utf8'))
stats['arithmetic']=mathlog['checks']
# Table 4. The two tree predictors are common to the two network caps.
data=defaultdict(Counter);per=defaultdict(Counter)
seen=set()
for r in read('regions/data/cases.csv.gz'):
    mid,u,upper,harm=[int(r[k]) for k in ('hold','U2','U_signed','U_harm')]
    assert harm>=upper>=u
    key=tokey(r)
    label=(key,r['center'],r['tolerance'],r['region'])
    assert label not in seen
    seen.add(label)
    for v in (['150'] if r['model']=='MLP' else ['600'] if r['model']=='MLP600' else ['150','600']):
        q=records[v,(key[0],key[1].replace('MLP600','MLP'))+key[2:]]
        assert (mid,u)==(int(q['hold']),int(q['U2']))
        ix=(v,*label[1:])
        obs={'scenarios':1,'held':mid<0,'retained':mid<0 and u<0,
             'signed':mid<0 and upper<0,'false':mid<0 and upper<0<=u,'harm':mid<0 and harm<0}
        data[ix].update(obs)
        per[ix+(r['task'],)].update(obs)
assert len(seen)==41472
assert stats['events'][0]['task_reversals'].keys()==tasks.keys()
assert tuple(round(stats['events'][0][k],2) for k in ('width_evidence','width_action','mean_width_change'))==(-40.67,89.72,49.05)
assert round(sum(int(fig5[0][k]) for k in ['resolved','unresolved'])/648,2)==-12.78
assert round(sum(int(fig5[1][k]) for k in ['resolved','unresolved'])/648,2)==33.59
for obs in stats['illustrations']:
    assert int(obs['delta2'])<int(obs['delta1'])<0 and int(obs['hold'])<int(obs['U1'])<0<int(obs['U2'])
assert mathlog['status']=='PASS' and mathlog['checks']['safe_stop_checks']==14271
for file,ag,keys in [('main',data,'version center tolerance region'),('by_task',per,'version center tolerance region task')]:
    for old in read('regions/data/'+file+'.csv'):
        a=ag[tuple(old[k] for k in keys.split())]
        assert a and all(a[k]==int(old[k]) for k in a)
rows=[];stats['regions']={}
for v in ['150','600']:
    for c,e in [('newton','base'),('fitted','base'),('fitted','1e-4'),('fitted','1e-3')]:
        a,b,d=[data[v,c,e,k] for k in ['ball','shift','curve']]
        assert a['signed']<=b['signed']<=d['signed'] and d['false']==0
        gains=[per[v,c,e,'curve',t]['signed']-per[v,c,e,'shift',t]['signed'] for t in tasks]
        if c=='newton':assert min(gains)>0
        rows.append([v,c.capitalize(),{'base':r'$\epsilon_0$','1e-4':r'$10^{-4}$','1e-3':r'$10^{-3}$'}[e],
          a['signed'],b['signed'],d['signed'],'+'+str(d['signed']-b['signed']),
          f"{d['signed']}/{d['retained']}",f"{d['signed']}/{d['held']}"])
        stats['regions']['_'.join([v,c,e])]=dict(ellipsoid=dict(d),task_gains=dict(zip(tasks,gains)))
table(4,rows)
write(ev/'checks.json',json.dumps(stats,indent=2,sort_keys=True)+'\n')
print('PASS: four tables, Figures 4 and 5,',n_scores,'scores,',fixed,'fixed transitions,',
      len(records),'paired comparisons,',len(seen),'unique region records.')
