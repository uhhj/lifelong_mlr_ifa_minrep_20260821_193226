"""Read-only audit of a completed epoch and the most recent resumable state."""
from adapt import *
def main():
    seed(42)
    torch.cuda.set_per_process_memory_fraction(.08)
    # Open atomically named files via a descriptor and keep CPU weights independent.
    ck=torch.load(OUT/'resume.pt',map_location='cpu',weights_only=True)
    assert ck['parent']==PARENT and ck['updates']==ck['sched']['last_epoch']
    assert all(sha(OUT/f)==v for f,v in ck['signature'].items())
    assert all(torch.isfinite(t).all()for t in ck['decoder'].values())
    assert all(float(o['step'])==ck['updates']for o in ck['opt']['state'].values())
    assert all(torch.isfinite(o[k]).all()for o in ck['opt']['state'].values()for k in ('exp_avg','exp_avg_sq'))
    history=ck['history']
    assert all(r['counts']==[0,0,0,4567] and r['updates']==457*r['epoch'] for r in history)
    assert len(history)==ck['updates']//457
    net=Decoder().cuda()
    va=data('val')
    ep=int(sys.argv[1]) if len(sys.argv)>1 else 1
    file=OUT/('epoch%03d.pt'%ep)
    x=torch.load(file,weights_only=True,map_location='cpu')
    assert x['updates']==457*ep and x['parent']==PARENT
    diff={k:sum(not torch.equal(v.cpu(),x['decoder'][n]) for n,v in net.state_dict().items() if n.startswith(k)) for k in ['temporal_transformer','policy_head']}
    assert all(diff.values())
    net.load_state_dict(x['decoder'],strict=True)
    val=report(net,va)
    err=max(abs(value-history[ep-1]['val'][name][k])for name,row in val.items()for k,value in row.items())
    assert err<1e-4
    print(json.dumps(dict(parent=PARENT,validated_epoch=ep,step=ck['updates'],sha=sha(file),completed_epochs=len(history),
                       changed=diff,max_error=err,peak_mib=int(torch.cuda.max_memory_reserved()/2**20))),flush=True)
if __name__=='__main__':main()
