"""Fit candidates from the same frozen baseline with one sample schedule."""
from objective_pull import *

def train(name,base,tr,va,ids,plan):
    conf=RUNS[name]
    if (D/(name+'_done.json')).exists():
        done=read(D/(name+'_done.json'))
        assert done['plan']==sha(D/'smoke.json')
        return done
    inc.seed(42)
    head,params,opt=make(base,conf)
    target=tr.make_targets(conf[0])
    arg=ids[0].clone()
    def backward():
        opt.zero_grad(set_to_none=True)
        value,info=cost(head,tr,target,arg,conf)
        value.backward()
        norm=nn.utils.clip_grad_norm_(params,10.,foreach=True)
        return torch.cat([info,norm.detach()[None]])
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):tmp=backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):stat=backward()
    graph.replay()
    torch.testing.assert_close(stat,tmp,atol=.0002,rtol=.002)
    assert abs(stat[0].item()-plan['smoke'][name]['batches'][0][0])<.002
    start=time.monotonic();avgstat=torch.zeros_like(stat)
    rec=[];best=None
    for step in range(1,STEPS+1):
        rate=conf[-1]*min(1.,step/65)*(.10+.9*.5*(1+math.cos(math.pi*step/STEPS)))
        opt.param_groups[0]['lr']=rate
        arg.copy_(ids[step-1]);graph.replay()
        opt.step();avgstat.add_(stat)
        if step%INTERVAL:continue
        ls=(avgstat/INTERVAL).tolist()
        avgstat.zero_()
        assert all(math.isfinite(v)for v in ls)
        values,number=validate(head,va)
        assert math.isfinite(number)
        row=dict(step=step,rate=rate,score=number,loss=ls,measures=brief(values),
                 sec=round(time.monotonic()-start,2))
        rec.append(row)
        if best is None or number<best['score']:
            best=row
            pt(name+'_best.pt',dict(model=head.state_dict(),base=WEIGHT,jaw=JAW_HASH,
                    name=name,updates=step,plan=sha(D/'smoke.json')))
        print(name,step,'loss',round(ls[0],4),'val',round(number,4),'seconds',row['sec'],flush=True)
        save(name+'_history.json',rec)
    state_safe(base,head)
    snap=load(D/(name+'_best.pt'))
    head.load_state_dict(snap['model'])
    metrics,number=validate(head,va)
    assert abs(number-best['score'])<1.e-5 and snap['updates']==best['step']
    state_safe(base,head)
    done=dict(variant=name,best=best,updates=STEPS,elapsed=round(time.monotonic()-start,2),
       sample_sha=plan['sample_sha'],plan=sha(D/'smoke.json'),head_sha=sha(D/(name+'_best.pt')),
       history_sha=sha(D/(name+'_history.json')),peak_mib=torch.cuda.max_memory_reserved()//1048576,metrics=metrics)
    save(name+'_done.json',done)
    assert unchanged()
    return done

def main():
    init()
    plan=read(D/'smoke.json')
    for field in ['training_code','train_data']:
        assert all(sha(D/k)==v for k,v in plan[field].items())
    assert json.loads(json.dumps(RUNS))==plan['arms']
    assert plan['updates']==STEPS and plan['interval']==INTERVAL
    base=decoder().policy_head
    tr=Samples('train',base);va=Samples('val',base)
    ids=tr.batches(STEPS)
    assert hashlib.sha256(numpy(ids).astype('<i8').tobytes()).hexdigest()==plan['sample_sha']
    v,n=validate(base,va)
    assert abs(n-plan['baseline_score'])<1e-5
    print('start',clock(),len(ids),ids.shape[1],flush=True)
    data=[train(name,base,tr,va,ids,plan)for name in RUNS]
    winner=min(data,key=lambda e:e['best']['score'])
    record=dict(when=clock(),baseline=WEIGHT,jaw=JAW_HASH,station_ok=unchanged(),
        chosen=winner['variant'],step=winner['best']['step'],sha=winner['head_sha'],plan=sha(D/'smoke.json'),
        train_script=sha(Path(__file__)),alternatives={v['variant']:dict(step=v['best']['step'],
             score=v['best']['score'],updates=v['updates'],head=v['head_sha'])for v in data})
    assert record['station_ok']
    save('selected.json',record)
    print('SELECTED',winner['variant'],record['step'],flush=True)
if __name__=='__main__':main()
