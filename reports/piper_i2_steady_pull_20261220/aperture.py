"""Change only width history in recorded eight-frame windows, offline only."""
from reencode import *
from ready_predictor import E15
from reduce_pull import metrics
@torch.inference_mode()
def sensitivity(which):
    init()
    config=merge(which)if which!='baseline'else P
    model=E15(config)
    a=read(D/'selected_comparison_private.json')['profiles']
    unions=dict(real=[],low=[],held=[])
    desc={}
    for i,row in enumerate(a):
        rec=Recorded(i);ar=cache(which,i)
        model.reset_history();model.clear_frames()
        for key in ('gripped','slip'):
            if not key in row['windows']:continue
            l,r=row['windows'][key]
            goals={k:[]for k in unions}
            for j in range(l,r):
                pix,raw,stamps,seq=rec.payload(j)
                for mode,value in [('real',None),('low',5.),('held',12.)]:
                    state=copy.deepcopy(raw)
                    if value is not None:
                        for x in state['state_rows']:x[6]=value
                        state['q'][6]=value
                    pred=model.predict_window(pix,state,stamps,seq)
                    assert model.trace['ready']
                    if mode=='real':
                        assert np.array_equal(pred[:6],numpy(ar['p'][j,:6]))
                    else:
                        assert np.allclose(np.array(model.trace['state_rows'])[:,6],value,atol=.001)
                    goals[mode].append(pred[:6])
            q=np.array([v['q'][:6]for v in rec.sent[l:r]])
            g={k:fk(np.asarray(v))[0]-fk(q)[0]for k,v in goals.items()}
            desc[str(i)+'_'+key]=g
            if i<5 and key=='gripped':
                for k in unions:unions[k].append(g[k])
        print(which,i,flush=True)
    desc['five']={k:np.vstack(v)for k,v in unions.items()}
    out={}
    for name,s in desc.items():
        delta=s['held']-s['low']
        state=metrics(s['real'])
        out[name]=dict(n=state['n'],mean={k:metrics(v)['mean']for k,v in s.items()},
           out2={k:metrics(v)['out2']for k,v in s.items()},shift_abs=rnd(abs(delta).mean(0)),
           largest=rnd(np.linalg.norm(delta,axis=1).max()))
    assert unchanged()
    save(which+'_width.json',dict(results=out,station_ok=True,at=clock(),widths=[5,12]))
    print('PASS',which,out['five'],flush=True)
if __name__=='__main__':sensitivity(sys.argv[1])
