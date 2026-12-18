"""Independent scalar replay, CPU, one archived observation at a time.
The saved E15 observation features are read only. No logits are used as labels.
"""
from compare import *
import math

def stream(m,data,matched):
    m=m.cpu().eval()
    hist=[]
    gap=0.;stamp=None;target=55
    codes={5:0,30:1,55:2}
    for k,x in enumerate(data['x'][0]):
        previous=codes[target]
        t=float(data['times'][k])
        width,three,seven=(float(v)for v in (x[-56:].reshape(8,7)[[7,4,0],6]*1000))
        rr=[sum(int(a!=55) for a in hist[-n:])/n for n in [1,8,24,48]]
        inp=data['stage'][0,k].clone()
        inp[21:25]+=torch.tensor(rr)*m.hscale
        proba=m.stage_model(inp)[8:17].softmax(-1)
        route=int(data['route'][0,k]) if matched else int(proba.argmax())
        native=x[-2616:]
        z=m.core.body((native-m.mu)/m.sd)
        if m.name=='A4':
            pose=x[CUES:CUES+6]
            gaps=torch.tensor([width,three,seven])
            motion=torch.cat([pose,(gaps-35)/25,torch.stack([(gaps[0]-gaps[1])/12,
                (gaps[0]-gaps[2])/18,pose[3:].norm()])])
            arm=m.motion(motion)
            visual=m.wrist(x[:CUES].view(1,4,16,24)).flatten()
            joint=m.fusion(torch.cat([visual,arm,visual*arm]))
            z+=m.delta(joint)
        has=float(stamp is not None)
        elapsed=0. if stamp is None else t-stamp
        assert elapsed>=0
        delta=[has*(target==55),has*(target!=55),has*math.log1p(elapsed*3),
            has*math.exp(-elapsed*4),has*math.exp(-elapsed),(width-30)/20,has*(gap-30)/20,
            has*(width-gap)/20,(width-three)/12,(width-seven)/20]
        context=m.event(torch.cat([torch.eye(3)[previous],torch.tensor(delta),proba]))
        vec=m.core.cond[0](torch.cat([z,m.core.targets[previous]]))+m.adjust(context)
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
    src.ch.setup()
    torch.set_num_threads(1)
    ctx=init_stage(s);token=state_audit()
    file=D/'paths_private.npz'
    assert sha(file)==read(D/'replay.json')['paths']
    pp=np.load(file)
    result={}
    for name in ['A2','A4']:
        m=(baseline(ctx)if name=='A2'else reload(ctx)).cpu().eval()
        for version in ('matched','causal'):
            key=name+'_'+version;rows=[]
            for i in range(8):
                data=database(i,name=='A4',device='cpu')
                a=stream(m,data,version=='matched')
                b=pp[key+str(i)]
                diff=np.flatnonzero(a!=b)
                rows.append(dict(i=i,n=len(a),different=len(diff),
                       binary=int(((a==55)!=(b==55)).sum()),first=int(diff[0])if len(diff)else None,
                       cpu_sha=digest(a),gpu_sha=digest(b),arm_sha=digest(array(data['arm']))))
            result[key]=rows
            print(key,[r['different'] for r in rows],flush=True)
    assert state_audit()==token
    verify(s)
    save('streaming',result)
    print('done',flush=True)
if __name__=='__main__':audit(Path(sys.argv[1]))
