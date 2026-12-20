"""Local-only numeric view for the interactive paired archive. No station action."""
from pathlib import Path
import numpy as np
import sys,json,hashlib
D=Path(__file__).resolve().parent
OLD=D.parent/'i2_contact_rail_20261220'
def fetch(f):return json.loads(f.read_bytes())
def package(name):
    models=['aligned',name]
    profiles=fetch(OLD/'aligned_series_private.json')
    series=[np.load(D/(m+'_private.npz')) for m in models]
    reports=[fetch(D/(m+'_field.json'))for m in models]
    runs=[]
    for i,v in enumerate(profiles['profiles']):
        p='r%d_'%i
        w=v['windows'].copy()
        a=np.array(profiles['curves'][i],float)
        assert a.shape[1]==23
        assert np.allclose(a[:,21],series[0][p+'obs'],atol=1e-4)
        base=series[0];new=series[1]
        for suffix in ['intent','direct','obs','tip']:
            assert np.array_equal(base[p+suffix],new[p+suffix])
        for k,s in enumerate(['raw','fixed']):
            assert np.max(abs(base[p+s]-a[:,11+k*3:14+k*3]))<.00011
        curves=np.c_[a[:,0],base[p+'raw'],base[p+'fixed'],base[p+'tip'],base[p+'direct'],
                     new[p+'raw'],new[p+'fixed'],new[p+'angular'],new[p+'intent'],a[:,21:]]
        row=dict(w=w,curves=curves.round(7).tolist(),loop=[s[p+'carried'].round(7).tolist()for s in series],
          z={},first=reports[0]['trials'][i]['first_open'])
        if row['first'] is not None:
            j=row['first']
            row['w']['release']=[j-8,j]
        for label in ['gripped','slip']:
            if label not in w:continue
            pre=p+label+'_'
            start=base[pre+'start']
            assert np.array_equal(new[pre+'start'],start)
            assert np.all(np.diff(start)==1)
            row['z'][label]=dict(first=int(start[0]),last=int(start[-1])+1,ms=base[pre+'duration'].round(2).tolist(),
                    views=[{k:s[pre+k].round(6).tolist() for k in ['path','sent']}for s in series])
        runs.append(row)
    return dict(title=name+' '+str(reports[1]['step']),runs=runs)
if __name__=='__main__':
    name=sys.argv[1]
    text=json.dumps(package(name),ensure_ascii=True,separators=(',',':'),allow_nan=False)
    (D/(name+'_view_private.json')).write_text(text)
    print('PASS',len(text))
