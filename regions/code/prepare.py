"""Archive just the public replay inputs needed for the fixed audit. No fitting."""
from pathlib import Path
import hashlib,datetime,json,shutil
import numpy as np
root=Path(__file__).resolve().parents[1]
prev=root.parent/'refit'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    assert __debug__
    inp=root/'inputs'
    inp.mkdir(exist_ok=True)
    raw={}
    for task in ['tet','appl','co2','air','elec','bank']:
        f=prev/'work'/(task+'.npz')
        g=prev/'work'/(task+'_param.npz')
        raw[f.name]=sha(f)
        raw[g.name]=sha(g)
        with np.load(f) as source,np.load(g) as params:
            block=source['block']
            keep={'block':block}
            for model in ['RF','HGB','MLP','MLP600']:
                keep[model+'S']=source[model+'S']
                keep[model+'Q']=source[model+'Q']
                keep[model+'X']=params[model+'X']
                y=params[model+'Y']
                n=len(y)-len(block)
                keep[model+'cal']=y[:n]
                for seed in ['4101','4102','4103']:
                    name=model+seed
                    rank=source[seed+'Ur']
                    keep[seed+'rank']=rank
                    # -2 is unresolved. -1 is checked and ineligible. 0/1 are checked outcomes.
                    for r in [4,8,12]:
                        keep[name+'w'+str(r)]=params[name+'U'+str(r)]
                        if r==4:continue
                        checked=rank<r
                        active=checked&source[seed+'m']
                        states=np.full(len(block),-2,dtype=np.int8)
                        states[checked]=-1
                        states[active]=y[n:][active]
                        keep[name+'state'+str(r)]=states
            np.savez_compressed(inp/(task+'.npz'),**keep)
    shutil.copyfile(prev/'data/bands.csv.gz',inp/'previous.csv.gz')
    print('Frozen audit inputs reconstructed')
