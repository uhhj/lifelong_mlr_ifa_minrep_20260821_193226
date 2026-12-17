"""Finish checks using only saved weights and frozen validation windows."""
from adapt import *
from datetime import datetime

def compare():
    seed(42)
    torch.cuda.set_per_process_memory_fraction(.08)
    done=read(OUT/'done.json')
    assert done['updates']==45700 and done['parent']==sha(ROOT/'ep009.pt')==PARENT
    assert done['history']==sha(OUT/'history.json') and done['storage']==sha(OUT/'replay_i2_ids.json')
    history=read(OUT/'history.json')
    assert len(history)==100 and all(row['epoch']==i and row['updates']==457*i and
        row['counts']==[0,0,0,4567] and row['ifa']==0 and math.isfinite(row['loss'])for i,row in enumerate(history,1))
    assert sha(OUT/'lowest_i2_val.pt')==done['best_i2'] and sha(OUT/'epoch100.pt')==done['final']
    assert min(history,key=lambda x:x['val']['I2']['nll'])['epoch']==done['epoch_i2']
    assert read(OUT/'replay_i2_ids.json')==[read(OUT/'train_ids.json')['I2'][i]for i in keep(4567)]
    net=Decoder().cuda()
    va=data('val')
    before=read(OUT/'base.json')
    measures={}
    biggest=0
    for which in ('base','lowest_i2_val','epoch100'):
        if which!='base':
            ck=torch.load(OUT/(which+'.pt'),weights_only=True,map_location='cpu')
            ep=ck['epoch']
            assert ck['parent']==PARENT and ck['updates']==ep*457
            assert ep==(100 if which=='epoch100' else done['epoch_i2'])
            net.load_state_dict(ck['decoder'],strict=True)
            ref=history[ep-1]['val']
        else:
            ref=before
            ep=0
        val=report(net,va)
        err=max(abs(value-ref[name][k])for name,row in val.items()for k,value in row.items())
        assert err<1e-4 and all(math.isfinite(x)for r in val.values()for x in r.values())
        biggest=max(err,biggest)
        measures[which]=dict(epoch=ep,val=val,delta={task:{k:row[k]-before[task][k]for k in ('mae','nll','jaw_agree')}for task,row in val.items()})
    save('final_audit.json',dict(observed=datetime.now().astimezone().isoformat(),updates=done['updates'],check=measures,max_error=biggest))
    print('verified',done['updates'],biggest,flush=True)
if __name__=='__main__':compare()
