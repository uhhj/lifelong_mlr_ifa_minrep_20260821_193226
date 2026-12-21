"""Reproduce both the vectorized teacher and the per-window training reference.
Float and discrete decisions are checked separately. No device or registry changes.
"""
from paired_precision import *
import bulk
from unittest.mock import patch
from sustain_predictor import geometry
def modes(head,z):
    _,_,logits=head.head.forward_fn(z)
    norm=logits-logits.logsumexp(1,keepdim=True)
    top=norm.topk(2)
    return dict(index=int(top.indices[0,0]),second=int(top.indices[0,1]),margin=float(top.values[0,0]-top.values[0,1]))
def serial(net,b):
    geo=v.measure(v.arr(b['x']),v.bands(v.arr(b['wrist'])))
    outputs=[]
    for i in range(8):
        idx=torch.where(b['ep']==i)[0]
        sub={k:b[k][idx]for k in ['x','f','t']}
        sub['ep']=torch.zeros_like(idx)
        values=v.chrono(net,sub,geo[idx.numpy()])
        outputs.append(values)
    return {k:torch.cat([s[k]for s in outputs]) for k in outputs[0]}
@torch.inference_mode()
def run():
    v.seed(921)
    p=folder/'native_val_private.npz'
    assert v.sha(p)==frozen('native_val.json')['private']
    h=dict(np.load(p))
    b=v.frozen('val')
    table=v.load(v.INC/'I2_val.pt')
    vis=table['feature'][:,1:3].reshape(-1,1024)[table['index']].float()
    hist=v.arr(b['x'][:,-56:]).reshape(-1,8,7)
    assert maximum(vis,h['visual'])==maximum(hist,h['x'][:,-56:].reshape(-1,8,7))==0.
    assert maximum(b['f'],h['f'])==maximum(b['t'],h['t'])==0.
    vt=bulk.Batched()
    expert=vt.single
    records=[]
    critical=frozen('paired_precision.json')['cached']['worst']
    mode={}
    stacked=[]
    for j in range(0,len(hist),256):
        a,b0=vis[j:j+256],hist[j:j+256]
        if j<=critical<j+len(a):
            row=critical-j
            old=expert.m.core.net.policy_head.head.forward_fn
            def inspect(x):
                pred=old(x)
                logits=pred[-1]
                norm=logits-logits.logsumexp(1,keepdim=True)
                top=norm[row].topk(2)
                mode['teacher']=dict(index=int(top.indices[0]),second=int(top.indices[1]),margin=float(top.values[0]-top.values[1]))
                return pred
            with patch.object(expert.m.core.net.policy_head.head,'forward_fn',side_effect=inspect):
                st,su,z=vt.pair(a.cuda(),b0)
        else:
            st,su,z=vt.pair(a.cuda(),b0)
        stacked.append((st,su,z.numpy()))
    st0,su0,zz=(np.concatenate(y)for y in zip(*stacked))
    base=[maximum(st0,b['steady']),maximum(su0,b['sustain'])]
    print('teacher',base,mode,flush=True)
    st,su,z=extract(expert,vis,hist)
    q=hist[critical:critical+1]
    expert.pair(vis[critical:critical+1].cuda(),q)
    arm=expert.m
    geom=geometry(q.astype(float),arm.sensor['constants'],(12.7,3.76,1.02,10.))
    context=expert.o[2].cpu()+torch.as_tensor(geom@arm.matrix[:geom.shape[1]],dtype=expert.o[2].dtype)
    mode['single']=modes(arm.core.net.policy_head,context.cuda().expand(10,-1).contiguous())
    mode['active_component']=int(h['components'][critical])
    print('modes',mode,flush=True)
    recalculated=np.where(h['active'][:,None],su,st)
    features=b['x'].clone();features[:,1542:2054]=torch.from_numpy(z)
    fmatch=maximum(features,h['x'])
    d=dict(b,x=features,steady=torch.from_numpy(st),sustain=torch.from_numpy(su))
    net=v.Restored().eval()
    dec=serial(net,d)
    target=v.moves(d,dec)
    ab=summary(target,h['axes'])
    width=v.WIDTH[v.arr(dec['code'])];ph=v.arr(dec['route'])
    stats=dict(n=len(width),profile=frozen('native_val.json')['profile'],
        movement=ab,features=fmatch,modes=mode,teacher=base,
        proposal=maximum(recalculated,h['proposal']),input_alignment='same eight pairs and measured states',
        widths=int(sum(width!=h['width'])),phases=int(sum(ph!=h['stages'])),
        logit_peak=maximum(dec['raw'],h['logits']),mix_peak=maximum(dec['prob'],h['mix']),
        source=v.sha(Path(__file__)),index=int(critical),sustain_weight=float(h['mix'][critical,2]),
        teacher_single_step_error=summary(np.where(h['active'][:,None],su0,st0),recalculated),
        prior_cached_features_max=maximum(features,b['x']),seq_rows=int(np.sum(h['active'])),commands=0)
    print('final',stats,flush=True)
    path=folder/'serial_precision.json'
    if not path.exists():
        with path.open('x')as f:json.dump(stats,f,indent=2)
    assert max(base)<1.e-9 and fmatch==0. and stats['proposal']<1.e-9
    assert stats['widths']==stats['phases']==0
    assert ab['max_rad']<1.e-6 and stats['logit_peak']<.002 and stats['mix_peak']<1.e-4
    assert mode['single']['index']==mode['active_component']
    print('PASS',flush=True)
if __name__=='__main__':run()
