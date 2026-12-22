"""Rebuild all counts, compare old fields, and validate each nested decision."""
from pathlib import Path
import pandas as pd,numpy as np
import json,sys,hashlib
root=Path(__file__).resolve().parents[1]
dest=Path(sys.argv[1]) if len(sys.argv)>1 else root/'data'
assert __debug__
p=pd.read_csv(dest/'cases.csv.gz')
s=pd.read_csv(dest/'segments.csv.gz')
keys='task model seed rate window cut'.split()
modes=['center','tolerance','region']
assert len(p)==41472 and not p.duplicated(keys+modes).any()
assert len(s)==6912 and (s.fitted_G<=np.sqrt(5)*1e-6).all()
assert (s.fitted_G==s.e4_G).all() and (s.e4_G==s.e3_G).all()
assert (p.U_signed==p.hold+p.phi_F+p.phi_M).all() and (p.U_harm==p.hold+p.pos_F+p.pos_M).all()
assert (p.U_harm>=p.U_signed).all() and (p.U_signed>=p.U2).all()
prior=pd.read_csv(root/'inputs/previous.csv.gz')
prior=prior[prior.method.isin(['newton_ball','curvature'])].copy()
prior['region']=prior.method.map({'newton_ball':'ball','curvature':'curve'})
z=p[p.center=='newton'].merge(prior,on=keys+['region'],validate='one_to_one',suffixes=('','_ref'))
assert len(z)==len(prior)==6912
for k in 'hold U2 phi_M phi_F pos_M pos_F'.split():
    assert (z[k]==z[k+'_ref']).all(),k
w=p.pivot(index=keys,columns=modes,values=['U_signed','U_harm'])
for field in ['U_signed','U_harm']:
    for center,e in [('newton','base'),('fitted','base'),('fitted','1e-4'),('fitted','1e-3')]:
        a,b,c=[w[field,center,e,r] for r in ['ball','shift','curve']]
        assert (a>=b).all() and (b>=c).all()
    for reg in ['ball','shift','curve']:
        a,b,c=[w[field,'fitted',e,reg] for e in ['base','1e-4','1e-3']]
        assert (a<=b).all() and (b<=c).all()
assert (p.groupby(keys)['hold'].nunique()==1).all() and (p.groupby(keys)['U2'].nunique()==1).all()
p=pd.concat([p[p.model!='MLP600'].assign(version=150),p[p.model!='MLP'].assign(version=600)],ignore_index=True)
p.model=p.model.replace({'MLP600':'MLP'})
p['held']=p.hold<0
p['retained']=p.held&(p.U2<0)
p['witness']=p.held&(p.U2>=0)
p['harm']=p.held&(p.U_harm<0)
p['signed']=p.held&(p.U_signed<0)
p['false']=p.signed&p.witness
p['undecided']=p.retained&~p.signed
p['gain_pricing']=p.signed&~p.harm
p['slack']=p.U_signed-p.U2
assert not p.false.any()
assert not (p.harm&~p.signed).any()
numbers=['held','retained','witness','harm','signed','gain_pricing','undecided','false']
def group(extra,filename):
    by=['version']+extra+modes
    ag=p.groupby(by,sort=False)
    q=ag[numbers].sum().join(ag.size().rename('scenarios')).join(ag.slack.mean().rename('mean_slack_all')).reset_index()
    assert (q.held==q.witness+q.signed+q.undecided).all()
    q['over_retained']=q.signed/q.retained
    q['over_held']=q.signed/q.held
    q['increment_signed']=q.groupby(by[:-1],sort=False).signed.diff()
    q['increment_harm']=q.groupby(by[:-1],sort=False).harm.diff()
    q.to_csv(dest/(filename+'.csv'),index=False,float_format='%.10g')
    return q
g=group([],'main')
for cols,filename in [(['rate','cut'],'by_transition'),(['task'],'by_task'),(['model'],'by_model'),(['task','rate','cut','model'],'strata')]:
    group(cols,filename)
idv=['version']+keys
long=p.loc[p.held,idv+['center','tolerance','hold','U2','region','U_signed','U_harm']]
wide=long.pivot(index=idv+['center','tolerance','hold','U2'],columns='region',values=['U_signed','U_harm'])
wide.columns=['_'.join(k) for k in wide.columns]
wide=wide.reset_index()
wide['gain_shift']=(wide.U_signed_ball>=0)&(wide.U_signed_shift<0)
wide['gain_curve']=(wide.U_signed_shift>=0)&(wide.U_signed_curve<0)
wide['gain_pricing']=(wide.U_harm_curve>=0)&(wide.U_signed_curve<0)
wide.to_csv(dest/'held.csv',index=False)
wide[wide.gain_curve].to_csv(dest/'curve_gains.csv',index=False)
comp=wide[(wide.center=='fitted')&(wide.tolerance=='base')&wide.gain_curve]
comp.to_csv(dest/'fitted_base_gain.csv',index=False)
e={'status':'PASS','unique_schedules_windows_thresholds':len(w),'segments':len(s),'scored_row_instances_without_threshold_duplication':int(s.rows.sum()),
   'cases':len(p[p.version==150])*2,'unique_cases':len(w)*12,'previous_rows_matched':len(z),'previous_fields_per_row':6,
   'fit_max_gradient':s.fitted_G.max(),'fit_median_gradient':s.fitted_G.median(),
   'witness_fails':int(p.false.sum()),'signed_below_U2':int((p.U_signed<p.U2).sum()),
   'fitted_ball_shift_U_different':int((wide.query('center=="fitted"').U_signed_ball!=wide.query('center=="fitted"').U_signed_shift).sum()),
   'projections_nested':True,'increasing_epsilon_nested':True,'nominal_epsilon':float(np.sqrt(5)*1e-6),'m':.02}
(dest/'checks.json').write_text(json.dumps(e,indent=2),encoding='utf8')
print(e)
print(comp.to_string(index=False))
print(g[['version','center','tolerance','region','harm','signed','increment_signed','undecided']].to_string(index=False))
