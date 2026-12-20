"""Local viewer with original, separately retained images. Private inputs and HTML stay off Git."""
from pathlib import Path
import json,base64,sys,hashlib
D=Path(__file__).resolve().parent
def render(archive,raw,output):
    ev=json.loads((D/'evidence.json').read_bytes())
    m=json.loads((D/'motion.json').read_bytes())
    data=json.loads(raw.read_bytes())
    cases=[]
    assert len(data)==8 and sum(map(len,data))==2161
    for i,r in enumerate(ev['cases']):
        pics={}
        for p in sorted(archive.glob(f'snap2[56]_{i}_*.jpg')):
            k=int(p.stem.split('_')[-1])
            if k>=r['n']:continue
            b=p.read_bytes()
            assert b.startswith(b'\xff\xd8') and b.endswith(b'\xff\xd9')
            pics[k]='data:image/jpeg;base64,'+base64.b64encode(b).decode('ascii')
        assert [106,127,120,122,118,141,137,126][i]in pics
        assert len(data[i])==r['n'] and all(len(a)==11 for a in data[i])
        for key,col in [('executed',5),('old',6),('new',7)]:
            seq=[u[col]for u in data[i]]
            assert [[j,g]for j,g in enumerate(seq)if not j or g!=seq[j-1]]==r[key]
        cases.append(dict(time=r['wall'][11:19],pics=pics,data=data[i],old=r['old'],new=r['new'],
                    actual=r['executed'],near=m['cases'][i]['sections']['near'],span=r['near']))
    packed=json.dumps(dict(cases=cases,all=m['aggregate']),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    text=(D/'viewer26.html.in').read_text(encoding='utf-8')
    assert text.count('__DATA__')==1 and '</script' not in packed
    target=text.replace('__DATA__',packed)
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(target,encoding='utf-8')
    print(len(cases),sum(len(c['pics'])for c in cases),len(target),hashlib.sha256(output.read_bytes()).hexdigest())
if __name__=='__main__':render(*map(Path,sys.argv[1:]))
