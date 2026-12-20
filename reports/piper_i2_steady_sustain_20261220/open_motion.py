"""Replay the historical missed-grasp tail with intact alternative open views.
These are short sensitivity calculations, not a claim that the scene was observed under the new policy.
"""
from recursive import *
from candidate import pathway,ContextReplay
from finger_sensitivity import alt
from recode import Trunk
from staged_replay import changes
@torch.inference_mode()
def run():
    seed();audit()
    expert=Experts();m=final()
    tr=Trunk();r=ContextReplay()
    w=response()
    records=[]
    for source,limit in [(2,120),(7,126)]:
        b=Trial(0,dict(miss=[131,201]),6)
        other=archive(source)
        p=pos(arr(other['q'][:limit,:6]))
        indices=abs(pos(b.q)[:,1:2]-p[None,:,1]).argmin(1)
        x=alt(b.b,tr,other,indices,106,'wrist',55.)
        b.obs=arr(x['x'][:,-56:]).reshape(-1,8,7)
        v=b.b['visual'].clone().view(-1,8,2,512)
        v[107:,:,1]=other['visual'][indices[107:]].view(-1,8,2,512)[:,:,1]
        b.v=v.view(-1,8,1024).cuda()
        st,su,z=expert.pair(b.v,b.obs)
        x['x'][:,1542:2054]=z
        b.b['x']=x['x'];b.b['stage']=x['stage']
        b.b['steady']=torch.from_numpy(st);b.b['sustain']=torch.from_numpy(su)
        out=pathway(r,m,x)
        data={'0_new_before':torch.from_numpy(out['before']),'0_new_w':torch.from_numpy(out['w'])}
        u=roll(b,'refined',expert,m,w,data,'paired')
        d=merge(u,u['ok'])
        d.update(ref=source,changes=changes(out['w']),valid=int(u['ok'].sum()),
           n_total=len(u['ok']),image_count=len(set(indices[b.ix])),elapsed='after recorded close')
        print(source,d['n'],d['changes'],d['measured']['mean'],d['any_close'],flush=True)
        records.append(d)
    save('open_motion.json',records)
    print('PASS')
if __name__=='__main__':run()
