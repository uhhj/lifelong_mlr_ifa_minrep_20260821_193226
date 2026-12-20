"""A diagnostic only. Change one aperture and leave views and all joints unchanged.
No such substitutions occur during the ordinary replay or inference.
"""
from refresh_state import *
from intermediate import extend
from motion_history import describe
def digest(d):
    r=counts(d)
    return dict(n=r['n'],pull=r['pull'],push=r['push'],up=r['up'],down=r['down'],side=r['side'],
                norm=r['norm'],mean=r['mean'],peak=r['peak'])
@torch.inference_mode()
def run(name):
    prep()
    assert name==val('locked')['choice']
    extend()
    m=MotionReplay()
    profiles=val(name+'_series_private')['profiles']
    table={}
    for label,segments in [('five',BOOK['hold']),('m7',BOOK['reference']),('slip',BOOK['empty'])]:
        parts=[]
        for i,tag in segments:
            batch=frozen(i)
            l,r=profiles[i]['windows'][tag]
            old=previous_cache('centered',i)
            now=cached(name,i)
            d=np.array([v['q'][:6]for v in Recorded(i).sent])[l:r]
            parts.append((batch['v'][l:r],batch['q'][l:r],old['p'][l:r,:6],now['p'][l:r,:6],d))
        v,a,baseline,adapted=[torch.cat(z).cuda()for z in list(zip(*parts))[:4]]
        pos=np.vstack([row[-1]for row in parts])
        expected=displacement(pos,numpy(adapted))
        before=displacement(pos,numpy(baseline))
        ref=digest(before)
        table[label]=dict(rail=ref,selected=digest(expected),substitution={})
        for k in ['rail',name]:
            m.use(k)
            y,_,_=m.predict(v,a)
            assert abs(y-numpy(baseline if k=='rail'else adapted)).max()<1.e-9
            for width in ([5.,12.]if k=='rail'else[4.,5.,6.,7.,8.,9.,12.,15.]):
                q=a.clone()
                q[:,-1,6]=width*.001
                y,_,_=m.predict(v,q)
                if k=='rail':assert abs(y-numpy(baseline)).max()<1.e-9
                vec=displacement(pos,y)
                table[label]['substitution'].setdefault(k,{})[str(int(width))]=digest(vec)
            print(label,k,{mm:v['pull']for mm,v in table[label]['substitution'][k].items()},flush=True)
    assert clean()
    save(name+'_swap',dict(rows=table,source=sha(Path(__file__)),latest_only=True,at=clock(),station_ok=True))
    print('PASS SWAP',flush=True)
if __name__=='__main__':run(sys.argv[1])
