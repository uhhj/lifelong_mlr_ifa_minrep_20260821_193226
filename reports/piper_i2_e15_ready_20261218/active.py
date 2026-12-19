"""Test decisions with the pre-response measured opening held constant at each switch."""
from optimize import *
from replay_heads import decode_main,fork,first,MM,time_ms

def prepare_cases():
    meta=read(ROOT/'probe_index.json')
    assert meta['index']==sha(A4DIR/'field_index.json')
    cases=[]
    for log in meta['logs']:
        i=log['i']
        p=ROOT/f'frozen_{i}.pt'
        assert sha(p)==log['hash']
        box=load(p)
        z=database(i,True)
        assert digest(array(z['arm']))==log['arm']
        z['stage'][1]=box['stage'].cuda()
        z['x'][1,:,-2616:]=box['x'].cuda()
        assert torch.equal(z['x'][0,:,:1542],z['x'][1,:,:1542])
        cases.append((log,z))
    return cases
def eval_probes(net,cases):
    u=Runner(net)
    records=[]
    for log,db in cases:
        z,states,g,stage=decode_main(u,db,False)
        ts=array(db['times']).astype(float)
        for p in log['probes']:
            start=p['start'];end=start+p['span']
            k=p['order']
            prev=[2,0,2,1,2][k]
            target=int(MM[[0,2,1,2,0][k]])
            items=[]
            for mode in [0,1]:
                path=fork(u,db,False,z,states,start,end,mode,override=prev)[0]
                at=first(path==target)
                if at is None:held=False
                else:held=bool((path[at:min(len(path),max(12,at+6))]==target).all())
                items.append(dict(hit=at,ms=time_ms(ts,start+at,start) if at is not None else None,
                    kept=held,late=int(at is None or at>=12),stable=bool(at is not None and (path[at:]==target).all()),
                    before=None if p['rise']is None else bool(at is not None and at<p['rise'])))
            seq=g[start:end];hit=first(seq==target)
            prior_clash=bool(g[start-1]!=int(MM[prev]))
            independent=bool(hit is not None and p['rise']is not None and hit<p['rise'] and not prior_clash)
            records.append(dict(i=log['i'],order=k,span=p['span'],prior_clash=prior_clash,
                pre_response=independent,rise=p['rise'],main=hit,real=items[0],frozen=items[1]))
    return records
@torch.inference_mode()
def evaluate(s,names):
    src.ch.setup()
    audit(s)
    ctx=init_stage(s)
    teacher=a4.reload(ctx).requires_grad_(False)
    inputs=prepare_cases()
    extras=[(log,convert(teacher,v))for log,v in inputs]
    for key in names:
        if key=='A4':u=teacher;cases=inputs
        elif key=='A2':
            u=a4.baseline(ctx)
            cases=[(log,dict(v,x=v['x'][...,-2616:])) for log,v in inputs]
        else:u=model(ctx,key);cases=extras
        v=eval_probes(u,cases)
        assert len(v)==28
        save('active_'+key,dict(name=key,records=v,index=sha(ROOT/'probe_index.json')))
        print(key,[(r['frozen']['hit'],r['rise'])for r in v if r['order']in(0,2)],flush=True)
    audit(s)
    print('done')
if __name__=='__main__':evaluate(Path(sys.argv[1]),sys.argv[2:])
