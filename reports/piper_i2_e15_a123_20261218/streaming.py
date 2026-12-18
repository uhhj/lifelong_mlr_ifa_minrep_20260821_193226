"""Independent scalar replay, CPU, one archived observation at a time.
The saved E15 observation features are read only. No logits are used as labels.
"""
from replay_heads import *
import math

def stream(m,data,matched):
    m=m.cpu().eval()
    hist=[]
    gap=0.;stamp=None;target=55
    codes={5:0,30:1,55:2}
    hidden=None
    for k,x in enumerate(data['x'][0]):
        previous=codes[target]
        t=float(data['times'][k])
        width,three,seven=(float(v)for v in (x[-56:].reshape(8,7)[[7,4,0],6]*1000))
        rr=[sum(int(a!=55) for a in hist[-n:])/n for n in [1,8,24,48]]
        inp=data['stage'][0,k].clone()
        inp[21:25]+=torch.tensor(rr)*m.hscale
        proba=m.stage_model(inp)[8:17].softmax(-1)
        route=int(data['route'][0,k]) if matched else int(proba.argmax())
        y=(x-m.mu)/m.sd
        z=m.core.body(y)
        if m.name=='A0':
            logits=m.core.cond(torch.cat([z,m.core.targets[previous]]))
        else:
            has=float(stamp is not None)
            time=0. if stamp is None else t-stamp
            assert time>=0
            delta=[has*(target==55),has*(target!=55),has*math.log1p(time*3),
                has*math.exp(-time*4),has*math.exp(-time),(width-30)/20,has*(gap-30)/20,
                has*(width-gap)/20,(width-three)/12,(width-seven)/20]
            features=torch.cat([torch.eye(3)[previous],torch.tensor(delta),proba])
            context=m.event(features)
            vec=m.core.cond[0](torch.cat([z,m.core.targets[previous]]))+m.adjust(context)
            if m.name=='A3':
                v=torch.cat([z,(torch.tensor([width,three,seven])-30)/20]).view(1,1,-1)
                _,hidden=m.gru(v,hidden)
                vec+=m.memory(hidden.flatten())
            logits=m.core.cond[2](F.gelu(vec))+m.cue(context)
        cls=int(logits.argmax())
        old=target
        if cls==2:target=55
        if cls==0 and target==55:target=30 if route in [3,4,5]else 5
        if old!=target:stamp=t;gap=width
        hist.append(target)
    return np.array(hist)
@torch.inference_mode()
def audit(s):
    ch.setup()
    torch.set_num_threads(1)
    lock=audit_run(s)
    ctx=init_stage(s)
    manifest=read(ROOT/'field_index.json')
    assert lock==manifest['lock']==read(ROOT/'replay.json')['lock']
    path=ROOT/'paths_private.npz'
    assert sha(path)==read(ROOT/'replay.json')['paths']
    pp=np.load(path)
    results={}
    for name in ['A0']+ORDER:
        model=selected_model(name,ctx).cpu().eval()
        for version in ['matched','causal']:
            records=[]
            for i,meta in enumerate(manifest['logs']):
                p=ROOT/f'field_{i}.pt'
                assert sha(p)==meta['private_hash']
                data=load(p)
                assert digest(data['arm'].numpy())==meta['arm_sha']
                pred=stream(model,data,version=='matched')
                base=pp[name+'_'+version+str(i)]
                differences=np.flatnonzero(pred!=base)
                records.append(dict(i=i,n=len(base),different=len(differences),
                    changed_binary=int(((pred==55)!=(base==55)).sum()),
                    first=int(differences[0])if len(differences)else None,
                    cpu_sha=digest(pred),gpu_sha=digest(base)))
            results[name+'_'+version]=records
            print(name,version,[r['different']for r in records],flush=True)
    assert lock==audit_run(s)
    dump('streaming',results)
    print('done',flush=True)
if __name__=='__main__':audit(Path(sys.argv[1]))
