"""Verify saved supplementary results and export the appendix tables. No model fitting."""
import csv, gzip, json, hashlib, sys, io, math
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product,combinations
assert __debug__
root=Path(__file__).resolve().parents[1]
src=root/'source'
frozen=root/'evidence/frozen'
def read(p):
    sub,name=p.split('/',1)
    path=frozen/p
    hashes={s.split('  ',1)[1]:s[:64] for s in (frozen/sub/'SHA256SUMS.txt').read_text().splitlines()}
    assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[name]
    with (gzip.open if p.endswith('gz') else open)(path,'rt',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def emit(path,s):
    if '--write' in sys.argv: path.write_bytes(s.encode())
    else: assert path.read_bytes()==s.encode(),path
def table(label,rows):
    emit(src/f'tables/table{label}.tex',''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in rows))
def ints(r,keys):return tuple(int(r[k]) for k in keys.split())
def uid(r):return tuple(r[k] for k in 'task model mech seed window price cut known'.split())
audit={}
order=defaultdict(Counter)
for r in read('audit/results/frontiers.csv.gz'):
    if r['rate'] not in ('25','50','75'):continue
    P,Q,K,L,d,s,i,j,U,W,a,b=ints(r,'P Q K price d s i j U W W10 W25')
    known=r['known']=='1'
    assert U==K+Q+(L-1)*P
    T=min(P,Q)
    ts=[T] if known else range(T+1)
    def base(t):return K+max(Q-t,(L-1)*(P-t))
    assert [max(base(t)+L*(t//q) for t in ts) for q in [T+1,10,4]]==[W,a,b]
    first=min((F(max(0,-(base(t)//L)),t) for t in ts if t and base(t)+L*t>=0),default=None)
    if W>=0:first=F(0)
    assert r['star']==('inf' if first is None else str(first))
    assert d<=P and s<=Q and int(r['delta'])==K+s-d+L*(i-j)
    bad=i*s>d*j
    assert int(r['valid_order'])==int(not bad)
    if r['rate']=='50':audit[uid(r)]=(P,Q,K,L,d*s>0 and not bad)
    if W<0:
        order[known,U>=0].update(total=1,bad=bad,false=int(r['delta'])>=0)
A=[]
for known in (True,False):
    a=order[known,False]
    b=order[known,True]
    for k,x in zip(['Unrestricted','Added','All'],[a,b,a+b]):
        A.append(['Known' if known else 'Unknown',k,f"{x['total']:,}",x['bad'],x['false']])
assert A[-1][-3:]==['4,659',60,2] and A[-2][-3:]==['86',15,2] and A[-3][-2]==45
A[3][0]=r'\hline '+A[3][0]
table('A1',A)
# Check each conditional rectangle at zero tolerance on the retrospective subset.
def cond(P,Q,K,L,known,counts):
    a,c,u,b,e,v=counts
    best=None
    for d in ([P] if known else range(a,P-u+1)):
        for s in ([Q] if known else range(b,Q-v+1)):
            im=c+d-a
            jm=e+s-b
            if c*s>jm*d: continue
            if d*s==0:h=im-e
            elif d<=s:
                j=max(e,(c*s+d-1)//d)
                h=min(im,d*j//s)-j
            else:
                i=min(im,d*jm//s)
                h=i-max(e,(s*i+d-1)//d)
            z=K+s-d+L*h
            best=z if best is None else max(best,z)
    return best
changes=defaultdict(Counter)
for r in read('audit/results/audit.csv.gz'):
    if r['budget']!='1':continue
    P,Q,K,L,ok=audit[uid(r)]
    if not ok: continue
    known=r['known']=='1'
    true=int(r['exact']); reset=int(r['reset'])
    assert true==cond(P,Q,K,L,known,ints(r,'a c u b e v'))
    changes[str(known)].update(n=1,exact=true<0,reset=reset<0,
        missed=true<0<=reset,extra=reset<0<=true)
assert all(c['n']==616 for c in changes.values())
assert [changes['False'][k] for k in ['exact','reset','missed','extra']]==[280,237,45,2]
lp=list(read('audit/results/lp.csv'))
log=json.loads((frozen/'audit/qa/math.json').read_text())['checks']
assert len(lp)==201 and log['interval_checks']==12000
B=[]
for title,fl in [('Grid',False),('Grid, then floor',True)]:
    n=unsafe=miss=0
    for r in lp:
        opt=int(r['optimum'])
        bound=F(r['dual_upper'])
        if fl:bound=math.floor(bound)
        assert bound>=opt
        n+=bound>opt
        for u in range(71):
            unsafe+=5*bound<=u<5*opt
            miss+=5*opt<=u<5*bound
    assert unsafe==0 and n==(4 if fl else 24)
    B.append([title,201,n,'14,271',unsafe,miss])
assert B[1][-1]==20
table('B1',B)
# Displacement diagnostics use the original training cap.
def original(r):return r['rate']=='50' and r['model']!='MLP600'
seg=[r for r in read('refit/data/segments.csv.gz') if original(r)]
nz=[r for r in seg if float(r['actual'])>1e-10]
under=[sum(float(r[h])+1e-10<float(r['actual']) for r in nz) for h in ['linear_H1','linear_H2']]
assert (len(seg),len(nz),under)==(2592,2526,[421,949])
reference={(r['cut'],r['method']):r for r in read('refit/data/bounds.csv') if r['version']=='150' and r['rate']=='50'}
bands=defaultdict(list)
for r in read('refit/data/bands.csv.gz'):
    if original(r):bands[r['cut'],r['method']].append(r)
C=[]
for method,name in [('global','Old point, global ball'),('actual','Observed Euclidean step'),('mahal','Observed Hessian step'),('direction','Absolute score change'),('signed','Directed score change'),('curvature','Newton point, local')]:
    z=[name];cert=[]
    for cut in 'BQ':
        sub=bands[cut,method]
        ref=reference[cut,method]
        assert len(sub)==648
        slack=sum(int(r['phi_M'])-int(r['hidden']) for r in sub)/648
        count=sum(int(r['hold'])<0 and sum(int(r[k]) for k in ('hold','seen','phi_M'))<0 for r in sub)
        assert abs(slack-float(ref['slack']))<1e-6 and count==int(ref['mixed'])
        z.append(f'{slack:.2f}');cert.append(count)
    C.append(z+cert)
table('C1',C)
C2=[]
for r in read('regions/data/main.csv'):
    if r['region']=='curve':
        C2.append([r['version'],r['center'],r['tolerance'],r['harm'],r['signed'],r['held']])
assert [t[3:5] for t in C2 if t[1]=='newton']==[['377','475'],['363','455']]
assert len(C2)==8
table('C1b',[[a[1].capitalize(),{'base':r'$\epsilon_0$','1e-4':r'$10^{-4}$','1e-3':r'$10^{-3}$'}[a[2]],*a[3:5],*b[3:5]] for a,b in zip(C2[:4],C2[4:]) if a[1:3]==b[1:3]])
pairs=list(read('refit/data/primary_pairs.csv'))
E=[];fig=[];raw=[]
for rate,cut in [('50','B'),('50','Q'),('75','B'),('75','Q')]:
    threshold='Cost' if cut=='B' else 'Quantile'
    start=int(rate)-25
    for cap,n in [('150',648),('600',648),('Trees',432),('MLP150',216),('MLP600',216)]:
        sub=[r for r in pairs if r['cut']==cut and r['rate']==rate and r['version']==('600' if cap.endswith('600') else '150')
             and (r['model']!='MLP' if cap=='Trees' else r['model']=='MLP' if cap.startswith('MLP') else True)]
        assert len(sub)==n
        c=Counter()
        for r in sub:
            a,b,z,w,y,g,h,j=ints(r,'U1 hold U2 B1 B2 upper_info upper_seen upper_hidden')
            assert g<=0 and b==a+g and z==b+h+j
            c.update(wider=y>w,rise=z>a,evidence=b<a,reverse=b<a<z,initial=a<0,mid=b<0,end=z<0,
                     lost=b<0<=z,added=z<0<=b,beforelost=a<0<=z,better=int(r['delta2'])<0)
        assert c['mid']-c['lost']+c['added']==c['end']
        raw.append({'start':start,'end_rate':rate,'threshold':threshold,'group':cap,'pairs':n,**c})
        if not cap.startswith('MLP'):
            E.append([str(start)+r'$\to$'+rate,threshold,cap,n,c['wider'],c['rise'],f"{c['reverse']}/{c['evidence']}",c['mid'],c['lost'],c['added'],c['end']])
        if cap=='150':
            up=[r for r in sub if int(r['U2'])>int(r['U1'])]
            vals=[sum(int(r[k]) for r in up) for k in ['upper_info','upper_seen','upper_hidden']]
            assert sum(vals)==sum(int(r['U2'])-int(r['U1']) for r in up)
            fig.append([start,int(rate),threshold,len(up),*vals,sum(vals)])
assert E[2][4:6]==[156,105] and [v[3] for v in fig]==[160,196,79,118]
for r in read('width/data/rising_subset.csv'):
    p=next(v for v in fig if v[1]==int(r['rate']) and v[2]==('Cost' if r['cut']=='B' else 'Quantile'))
    assert int(r['rows'])==p[3] and all(abs(float(r[k])-a/p[3])<1e-6 for k,a in zip(['upper_info','upper_seen','upper_hidden','net'],p[4:]))
extended=[]
for x in raw:
    name={'150':'All 150','600':'All 600','Trees':'Trees','MLP150':'Net 150','MLP600':'Net 600'}[x['group']]
    extended.append([str(x['start'])+r'$\to$'+str(x['end_rate']),x['threshold'],name,x['pairs'],x['wider'],x['rise'],f"{x['reverse']}/{x['evidence']}",x['mid'],x['lost'],x['added'],x['end']])
for i in range(0,20,5):
    for j in [0,1]:
        for k in ('pairs','wider','rise','reverse','evidence','mid','lost','added','end'):
            assert raw[i+j][k]==raw[i+2][k]+raw[i+3+j][k]
for i in (5,10,15):extended[i][0]=r'\hline '+extended[i][0]
table('E1',extended)
buf=io.StringIO()
w=csv.writer(buf,lineterminator='\n')
w.writerow('start end threshold cases evidence resolved unresolved net'.split())
w.writerows(fig)
emit(src/'figures/figureE1.csv',buf.getvalue())
tot=Counter()
for r in read('audit/results/scores.csv.gz'):
    if (r['policy'],r['known'],r['mech'],r['price'],r['rate'])!=('D','0','U','5','50'):continue
    d,f,u,all_u=ints(r,'delta full U Uall')
    assert u<=all_u
    tot.update(n=1,changed=(d<0)!=(f<0),opposite=d*f<0,record=u<0 and r['cut']=='B',full=all_u<0 and r['cut']=='B')
assert list(tot.values())==[1296,32,16,135,126],tot
out=dict(order=A,conditioning=changes,dual=B,diagnostics=C,tolerances=C2,segment_under=under,scope=tot,robustness=raw,rising=fig)
emit(root/'evidence/appendices.json',json.dumps(out,indent=2)+'\n')
print("PASS: order, conditional bounds, grid, displacements, tolerance sets, coverage, subgroups and selected changes.")
