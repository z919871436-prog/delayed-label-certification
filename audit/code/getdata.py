import urllib.request as url, hashlib, zipfile,io,concurrent.futures as cf,json,time
from pathlib import Path
sources=dict(tet='849/power+consumption+of+tetouan+city',appl='374/appliances+energy+prediction',co2='357/occupancy+detection',air='501/beijing+multi+site+air+quality+data',bank='222/bank+marketing',elec='https://maxhalford.github.io/files/datasets/electricity.zip')
def read(k):
    f=Path('raw',k+'.zip')
    s=sources[k];s=s if s.startswith('https') else 'https://archive.ics.uci.edu/static/public/'+s+'.zip'
    if not f.exists():
        for j in range(3):
            try:
                data=url.urlopen(s,timeout=120).read()
                assert zipfile.is_zipfile(io.BytesIO(data))
                f.write_bytes(data);break
            except Exception as e:
                print(k,e,flush=True);time.sleep(1)
        else:return
    print(k,f.stat().st_size,zipfile.ZipFile(f).namelist()[:6],flush=True)
    return [s,hashlib.sha256(f.read_bytes()).hexdigest()]
if __name__=='__main__':
    Path('raw').mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(6) as pool:
        d=dict(zip(sources,pool.map(read,sources)))
    p=Path('inputs.json')
    if all(d.values()):
        if p.exists():assert d==json.loads(p.read_text())
        else:p.write_text(json.dumps(d,indent=2))
    else:raise RuntimeError('archive unavailable')
