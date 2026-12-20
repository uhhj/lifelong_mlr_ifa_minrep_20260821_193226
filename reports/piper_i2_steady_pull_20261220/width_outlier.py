"""Locate the maximal 5/12 mm sensitivity from the fixed eight-frame replays."""
from aperture import *

@torch.inference_mode()
def one(which):
    init()
    data=read(D/(which+'_width.json'))['results']
    name=max((k for k in data if k.endswith('gripped')and int(k.split('_')[0])<5),
             key=lambda k:data[k]['largest'])
    i=int(name.split('_')[0])
    m=E15(merge(which));m.reset_history();m.clear_frames()
    r=Recorded(i);a=cache(which,i)
    l,h=read(D/(which+'_comparison_private.json'))['profiles'][i]['windows']['gripped']
    records=[]
    for j in range(l,h):
        pix,raw,stamps,seq=r.payload(j)
        trials=[]
        for width in (None,5.,12.):
            state=copy.deepcopy(raw)
            if width is not None:
                for row in state['state_rows']:row[6]=width
                state['q'][6]=width
            p=m.predict_window(pix,state,stamps,seq)
            if width is None:assert np.array_equal(p[:6],numpy(a['p'][j,:6]))
            diff=fk(np.asarray(p[:6]))[0]-fk(np.asarray(raw['q'][:6]))[0]
            trials.append([int(m.trace['component']),diff])
        span=float(np.linalg.norm(trials[1][1]-trials[2][1]))
        records.append(dict(trial=i+1,window=j,modes=[x[0]for x in trials],shift=rnd(span),
                  differences=rnd(np.array([x[1] for x in trials]))))
    v=max(records,key=lambda t:t['shift'])
    assert v['shift']==data[name]['largest']==data['five']['largest']
    v.update(n=len(records),flips=sum(t['modes'][1]!=t['modes'][2]for t in records))
    assert unchanged()
    save('width_outlier.json',v)
    print('PASS',v,flush=True)
if __name__=='__main__':one(sys.argv[1])
