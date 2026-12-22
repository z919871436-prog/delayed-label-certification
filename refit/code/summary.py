from fitplus import np,pd,R,Path,json,lock
lock()
def read(k):return pd.read_csv(R/(k+'.csv.gz'),low_memory=False)
def save(z,k):z.to_csv(R/(k+'.csv'),index=False,float_format='%.9g')
def versions(x):
    z=x[x.model!='MLP'].copy();z['version']=600;z.model=z.model.replace('MLP600','MLP')
    return pd.concat([x[x.model!='MLP600'].assign(version=150),z],ignore_index=True)
raw=read('records')
assert len(raw)==110592
d=versions(raw)
d['rise']=d.U2>d.U1;d['wider']=d.B2>d.B1
d['evidence']=d.upper_info<0;d['reverse']=d.rise&d.evidence
d['before']=d.U1<0;d['held']=d.hold<0;d['end']=d.U2<0;d['better']=d.delta2<0
d['lost']=d.before&~d.end;d['foregone']=d.held&~d.end;d['added']=~d.held&d.end
d['triple']=d.lost&d.reverse&(d.delta2<d.delta1);d['real_gain_lost']=d.lost&d.better
d['pointwise']=(d.n001+d.n110)==0;d['hidden_up']=d.upper_hidden>0
d['base0']=(d.price-1)*(d.n001-d.n010);d['base1']=d.n110-d.n101
d['harm']=(d.price-1)*d.n001+d.n110
d['benefit']=(d.price-1)*d.n010+d.n101
d['action']=d.upper_seen+d.upper_hidden
d['large_side']=d.n001>0
d['cross_if_remove001']=(d.U2-(d.price-1)*d.n001<0)&d.foregone
d['cross_if_remove110']=(d.U2-d.n110<0)&d.foregone
d['no_hid_action_loss']=(d.hold+d.upper_seen>=0)&d.held
d['no_seen_action_loss']=(d.hold+d.upper_hidden>=0)&d.held
d['near10_share']=d.near10/d.M.clip(lower=1)
d['strict_gain']=d.delta2<d.delta1
assert not (d.pointwise&d.hidden_up).any() and (d.base0+d.base1==d.upper_hidden).all()
counts='before held end better lost foregone added evidence reverse rise wider triple real_gain_lost pointwise hidden_up M S0 S1 near10 near25 near10_001 near10_110 n001 n010 n101 n110 eligible001 eligible110 large_side cross_if_remove001 cross_if_remove110 no_hid_action_loss no_seen_action_loss strict_gain'.split()
means='U1 U2 hold B1 B2 upper_info upper_seen upper_hidden base0 base1 harm benefit action near10_share'.split()
def digest(z,keys):
    g=z.groupby(keys)
    t=g[counts].sum().join(g[means].mean()).join(g.size().rename('rows')).reset_index()
    assert (t.held+t.added-t.foregone==t.end).all()
    t['mass10']=t.near10/t.M;t['mass25']=t.near25/t.M
    t['chance001']=t.n001/t.eligible001;t['chance110']=t.n110/t.eligible110
    return t
save(digest(d,['version','mech','known','price','rate','cut']),'full_grid')
v=d.query("mech=='U' and known==0 and price==5 and rate in (50,75)").copy()
main=['version','rate','cut']
save(digest(v,main),'primary')
save(digest(v,main+['model']),'model')
save(digest(v,main+['task']),'task')
save(digest(v[v.model=='MLP'],main+['task']),'mlp_task')
save(v[v.lost],'loss_cases')
save(v[v.triple],'strict_examples')
save(v,'primary_pairs')
save(pd.concat([digest(y,main).assign(subset=name) for name,y in [('held',v[v.held]),('foregone',v[v.foregone]),('added',v[v.added]),('reverse',v[v.reverse]),('retained',v[v.held&v.end])]]),'subgroups')
idx=['version','task','model','seed','window','rate']
m=v.query("cut=='B'").merge(v.query("cut=='Q'"),on=idx,suffixes=('_b','_q'),validate='1:1')
dual=m[m.held_b&m.held_q]
save(dual.groupby(['version','rate']).agg(n=('task','size'),keep_b=('end_b','sum'),keep_q=('end_q','sum'),b_loss=('foregone_b','sum'),q_loss=('foregone_q','sum'),n001b=('n001_b','sum'),n001q=('n001_q','sum'),near_b=('near10_b','sum'),near_q=('near10_q','sum'),M=('M_b','sum')).reset_index(),'both_held')
paired=[]
for (ver,r),z in m.groupby(['version','rate']):
    for metric in ['near10','near25','n001','n110','n010','n101','upper_hidden','upper_seen','U2','hold','action','base0','base1']:
        w=z[metric+'_q']-z[metric+'_b']
        paired.append(dict(version=ver,rate=r,quantity=metric,q_minus_b=w.mean(),greater=(w>0).sum(),equal=(w==0).sum(),less=(w<0).sum()))
save(pd.DataFrame(paired),'paired_thresholds')
mlp=v[v.model=='MLP']
id2=['task','model','seed','window','rate','cut']
pm=mlp[mlp.version==150].merge(mlp[mlp.version==600],on=id2,suffixes=('_150','_600'),validate='1:1')
save(pm,'mlp_paired')
pairs=[]
for (r,cut),z in pm.groupby(['rate','cut']):
    for name in ['held','end','rise','wider','reverse','foregone','lost','triple','better']:
        x=z[name+'_150'];y=z[name+'_600']
        pairs.append(dict(rate=r,cut=cut,metric=name,both=(x&y).sum(),only150=(x&~y).sum(),only600=(~x&y).sum(),neither=(~x&~y).sum()))
save(pd.DataFrame(pairs),'mlp_changes')
seg=versions(read('segments'))
assert len(seg)==2*2*4*648
ss=[]
for idx,z in seg.groupby(['version','rate']):
    w=z[z.actual>1e-10]
    for u in ['global_r','j_only','linear_H1','linear_H2','residual_r','newton_error']:
        ratio=w[u]/w.actual
        ss.append(dict(version=idx[0],rate=idx[1],radius=u,all=len(z),nonzero=len(w),under=(w[u]+1e-10<w.actual).sum(),
            median=ratio.median(),p10=ratio.quantile(.1),p90=ratio.quantile(.9),median_actual=w.actual.median()))
save(pd.DataFrame(ss),'radii')
bands=versions(read('bands'))
cols=['version','task','model','seed','window','rate','cut']
c=bands.merge(v[cols+['upper_hidden','upper_seen','U2','hold','held','end','harm','benefit','lost']],on=cols,suffixes=('','_ref'),validate='m:1')
assert len(c)==len(v)*9
for x,y in [('hold','hold_ref'),('hidden','upper_hidden'),('seen','upper_seen'),('U2','U2_ref'),('harm','harm_M')]:assert (c[x]==c[y]).all()
c['wrongH']=c.phi_M<c.hidden;c['wrongF']=c.phi_F<c.seen
c['slack']=c.phi_M-c.hidden;c['slack_pos']=c.pos_M-c.harm_M
c['both_slack']=c.slack+c.phi_F-c.seen
c['correct']=c.held&c.end
c['mixed']=c.held&(c.hold+c.phi_M+c.seen<0)
c['both']=c.held&(c.hold+c.phi_M+c.phi_F<0)
c['positive_only']=c.held&(c.hold+c.pos_M+c.pos_F<0)
c['false_mixed']=c.mixed&~c.end;c['false_full']=c.both&~c.end
c['negative_bound']=c.phi_M<0
assert not c[~c.method.isin(['lin1','lin2'])][['false_mixed','false_full','wrongH','wrongF']].any().any()
assert ((c.phi_M==c.harm_M)&(c.phi_F==c.harm_F))[c.method=='signed'].all()
def bd(c,key):
    g=c.groupby(key)
    return g['held correct mixed both positive_only false_mixed false_full wrongH wrongF negative_bound'.split()].sum().join(g['hidden phi_M slack slack_pos both_slack'.split()].mean()).join(g.slack.median().rename('median_slack')).join(g.size().rename('rows')).reset_index()
save(bd(c,main+['method']),'bounds')
save(bd(c,main+['method','task']),'bounds_task')
save(bd(c[c.model!='MLP'],main+['method']),'bounds_trees')
save(bd(c[c.held],main+['method']),'bounds_held')
e=c[(c.method=='global')&c.held].copy()
save(e[cols+['r_safe','supremum_allowed','hold','U2']],'safe_radii')
save(e.groupby(main).agg(rows=('task','size'),finite=('r_safe',lambda x:np.isfinite(x).sum()),closed=('supremum_allowed','sum'),median=('r_safe','median')).reset_index(),'safe_summary')
print(len(c),len(seg))
Path('qa/summary.json').write_text(json.dumps(dict(status='PASS',new_records=len(raw),methods=len(c),segments=len(seg),versions_share_trees=True),indent=2))
