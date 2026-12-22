"""Reproduce the paper. Default is read-only with respect to data and models."""
from pathlib import Path
import sys,os,subprocess,hashlib,shutil,argparse
P=Path(__file__).resolve().parent
def invoke(part,script,*args):
    print('Running',part,script,*args,flush=True)
    subprocess.run([sys.executable,'-B',script,*args],cwd=P/part,check=True,
                   env={**os.environ,'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1',
                        'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
def verify():
    if not __debug__:raise RuntimeError('Run without -O')
    for line in (P/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        digest,file=line.split('  ',1)
        if hashlib.sha256((P/file).read_bytes()).hexdigest()!=digest:
            raise ValueError('Changed release file: '+file)
    print('Release files match.',flush=True)
def frozen():
    invoke('evidence','check_results.py')
    invoke('evidence','check_appendices.py')
    invoke('reference','check.py')
    invoke('reference','check_tasks.py')
def generated(args):
    for sub in ['audit/qa','audit/results','refit/data','refit/qa','regions/data']:
        (P/sub).mkdir(exist_ok=True,parents=True)
    if args.mode=='full':
        invoke('audit','code/getdata.py')
        invoke('audit','code/check_inputs.py')
        invoke('audit','code/fit.py')
    else:
        for f in ['audit/cache/tet.npz','refit/work/tet_param.npz','audit/raw/elec.zip']:
            if not (P/f).exists():raise FileNotFoundError('Missing local cache: '+f)
        invoke('audit','code/check_inputs.py')
    invoke('audit','code/replay.py')
    invoke('audit','code/verify.py')
    if args.mode=='full':invoke('refit','code/fitplus.py')
    for x in ['grid','bands','summary']:invoke('refit','code/'+x+'.py')
    for x in ['prepare','regions','independent','summarize']:invoke('regions','code/'+x+'.py')
    for x in ['evidence','regions_check','joint']:invoke('analysis',x+'.py')
    invoke('analysis','rigorous.py','all',str(args.jobs))
    invoke('analysis','verify.py')
    invoke('analysis','compare.py')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',nargs='?',default='check',choices=['check','inputs','figures','full','cached'])
    parser.add_argument('--jobs',type=int,default=2)
    args=parser.parse_args()
    if args.jobs<1:parser.error('jobs must be positive')
    verify()
    frozen()
    if args.mode=='inputs':invoke('audit','code/check_inputs.py')
    if args.mode=='figures':
        for m in ['1','2','3','4','5','E1']:invoke('source/figures','figure'+m+'.py')
    if args.mode in ['full','cached']:generated(args)
    print('PASS',args.mode)
