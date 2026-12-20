"""Check the training surrogate against the original per-call map on separate logs."""
from response_data import *
from short_response import forecast

@torch.no_grad()
def test_direct():
    init()
    base=decoder().policy_head
    b=Response(Samples('val',base),'val',base)
    w,info=kernel(samples('train'))
    assert info==b.h_params['kernel']
    examples=samples('val')
    stats={}
    for key in ('steady','mixture'):
        head=copy.deepcopy(base)
        if key!='steady':head.load_state_dict(candidate(key)['model'])
        test=b.h_all[:b.true_n]
        mu,_,l=rawhead(head,b.z[b.h_seq[test].reshape(-1)])
        v=(modal(mu,l)[:,:6]*b.u).view(-1,6,6)
        path,lead=b.h_roll(v,test)
        k=0;units=[];faults=0
        for t in examples:
            ix=t.windows(6)
            ix2=ix[:,None]+np.arange(6)
            d=np.zeros_like(t.q)
            d[ix2]=numpy(v[k:k+len(ix)])
            assert np.max(abs(d[ix2]-numpy(v[k:k+len(ix)])))<1e-7
            a=dict(p=torch.as_tensor(np.c_[t.q+d,np.full(len(t.q),5.)]),m5=torch.zeros(len(t.q)))
            values=forecast(t,a,w,6,'anchored',t.segment)
            faults+=int((~values['ok']).sum())
            units.append(np.stack([values['measured'],values['command']],1))
            k+=len(ix)
        assert k==b.true_n and faults==0
        err=abs(np.concatenate(units)-numpy(path[:,1:]))
        largest=rnd(err.max(),8)
        assert largest<.002,largest
        stats[key]=dict(n=k,peak_error_mm=largest,peak_gap_deg=rnd(np.degrees(numpy(lead).max())),errors=faults)
    assert unchanged()
    save('response_check.json',stats)
    print('PASS',stats,flush=True)
if __name__=='__main__':test_direct()
