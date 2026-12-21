"""Lock one candidate by validation only before the test split and the four private trajectories."""
from choose35 import *
@torch.no_grad()
def lock():
    init()
    assert not any((D/(f+'.json')).exists()for f in ['lock','index_test','field'])
    r=read(D/'selection.json');v=r['scores']
    key=min(v,key=lambda k:(v[k]['score'],k))
    assert r['order'][0]==key
    n=readnet(key)
    val=data('val');assert criteria(n,val)==v[key]
    m=torch.jit.script(n).eval()
    path=D/'release_bridge.pt'
    assert not path.exists()
    m.save(str(path))
    z=torch.jit.load(str(path),map_location='cpu').eval()
    assert np.array_equal(output(z,val),output(n,val))
    hold=val['hold'];e=output(z,val)
    one=np.stack([array(z(torch.tensor(val['features'][k:k+1]),torch.tensor(val['progress'][k:k+1]),torch.tensor(val['proxy'][k:k+1,0])))[0] for k in np.flatnonzero(hold)])
    assert np.array_equal(one[:,:2]>0,e[hold,:2]>0)
    result=dict(utc=stamp(),selected=key,weights=sha(D/(key+'.pt')),export=sha(path),bytes=path.stat().st_size,
        selection=sha(D/'selection.json'),candidates=len(v),val_one_step_discrepancy=np.max(abs(one-e[hold])),
        val_one_step_count=len(one),model=audit(),trained_on=read(D/'samples_train.json')['digest'],
        protected_files={k:sha(D/k)for k in ('fit35.py','head35.py','selection.py','choose35.py','second.py','dataset.py','index35.py')})
    save('lock',result)
    print('LOCK',key,result['export'])
if __name__=='__main__':lock()