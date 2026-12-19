"""Read-only E15 + A4 feature source for offline refinement."""
from pathlib import Path
import sys,json,hashlib,time,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
A4DIR=ROOT.parent/'i2_e15_A4_20261218'
sys.path.insert(0,str(A4DIR))
import refine as a4
from refine import (src,old,ft,read,load,sha,init_stage,station_audit,PIN,CP,CACHE,BASE,INC,digest,
        observations,advance,Runner,DemoEval,array,Feedback,teacher_start,seed,snapshot,restore,trainables,rank,PHASES)
import replay_heads as field
from transition_data import pack,tile,side,CUES
from field_setup import database
A4HASH='28c56016ec777fd36c72bcb9326d73b4fea4b7b86c865b5ff8868cfd7b1cfd97'
EXPECTED={
  "scalar.py": "57178186435d45cbb46937ae3d4a1c63ccecaa5b2633500e0f5e197afe023aa7",
  "field_setup.py": "bbe8725c029d721a89eeb42ca38853305fce5ed7166cada3b7761abd66ebc012",
  "sensitivity.py": "e68084e8b5ab07bcb7b05e0d7b5d3f66ec8872ee08af56e14b839ada25312fc3",
  "agreement.py": "f7a9659e4146ffe1b5f71de4c77a8c8412da23304e253be9961fb2adb7bed71a",
  "support.py": "1b61ccc54bc144472810948e5daf1eea6d261727aa1766dae41c6eadb8c59e62",
  "refine.py": "f6441332787a3184d0bc44d20542dcb5cec0e003605c4bf1dd8f8962f9ec7256",
  "check_demos.py": "93982571dff5dbaef476a3431accd8c386364de02250bcc7dee21c67bb6ff297",
  "transition_data.py": "7fcf4047df3e193c0aecd78ec0aba3d9bd12470181fd75580760bf6f16a3dcea",
  "compare.py": "02a721656f02e5e24507c38947f8a31efdcb43546caa8a908a529d59b6733b2a",
  "fit_a4.py": "7759fbb6786c3a7f0c08b2b3758172a32ee3876d21996a937316addc7851aaaa",
  "lock.json": "114f8fa7a34f2b55ce824f36f37fb64ffb086fcd6ad85b42a3a6d46a6b002720",
  "A4.json": "47648c3d310ce9067a2b7ab9471dc7f2eb959bef81aeb2a903b1cc343737abc4",
  "prepared.json": "cd8348a037c86298504bc464fd6ee78072bbb3a5a539d859cb5c13f93e3b83ca",
  "smoke.json": "0c1397a79ffdb8a64f06154b8f95c7b3d535e982cd74aa79de36d2fe25aa1bd1"
}
def audit(s):
    for k,h in EXPECTED.items():assert sha(A4DIR/k)==h,k
    a=a4.verify(s);a4.check_lock()
    assert a4.PARENT==sha(BASE/'A2.pt')
    assert sha(A4DIR/'A4.pt')==A4HASH
    assert read(A4DIR/'A4.json')['best']['epoch']==18
    assert sha(CACHE/'selection.json')=='94c948780e2bbe729bede1aebcd45442a5927a766bf96eca3032d24b33e777dc'
    return a
def save(name,obj):
    file=ROOT/(name+'.json')
    part=file.with_suffix('.partial')
    part.write_text(json.dumps(obj,default=src.js,allow_nan=False,separators=(',',':'))+'\n')
    part.replace(file)
def private(name,obj):
    file=ROOT/(name+'.pt')
    temp=file.with_suffix('.part')
    torch.save(obj,temp)
    temp.replace(file)
    return sha(file)

def compact(m,x):
    # Raw features are built from one 8-frame observation only. No model history,
    # desired label, absolute time or recording order enters the observation.
    w=observations(x)
    z,h=m.augmented(x,w)
    joint=x[...,-56:].reshape(*x.shape[:-1],8,7)
    q=joint[...,:6]
    ends=(q[...,-1,:]-q[...,0,:])/.12
    late=(q[...,-1,:]-q[...,-4,:])/.05
    local=(q[...,-1,:]-q[...,-2,:])/.02
    fk=x[...,CUES:CUES+6]
    vel=fk[...,3:6]
    pose=torch.cat([fk,vel.norm(dim=-1,keepdim=True),vel.abs(),
        (w-35.)/25.,(w[...,:1]-w[...,1:])/15,ends,late,local],-1)
    probs=m.substage(h).softmax(-1)
    goal=m.opening(h).softmax(-1)
    # 192 old jaw features, 64 visual/motion features, 15 beliefs, 33 continuous
    # cues and the unmodified 8 x 7 state. The final state layout is unchanged.
    return torch.cat([z,h,probs,goal,pose,x[...,-56:]],-1)

@torch.no_grad()
def convert(m,data):
    x=data['x']
    compacted=torch.cat([compact(m,a)for a in x.reshape(-1,x.shape[-1]).split(512)])
    result=compacted.reshape(*x.shape[:2],-1)
    assert torch.isfinite(result).all() and result.shape[-1]==360
    assert torch.equal(result[...,-56:],x[...,-56:])
    return dict(data,x=result)
def preflight(s):
    src.ch.setup();prev=audit(s)
    ctx=init_stage(s);m=a4.reload(ctx).requires_grad_(False)
    rec=dict(source=EXPECTED,base=PIN,parent=A4HASH,phase_hashes=ctx[-1],
        split_hash=prev['split_hash'],index_hash=prev['index_hash'],station=prev['station'])
    dbs={}
    for key in ('train','val'):
        batch,d=a4.split(key,True)
        item=read(A4DIR/'prepared.json')[key]
        if key=='val':
            row=DemoEval(batch,d).run(Runner(m))
            assert row['counts']==read(A4DIR/'A4.json')['best']['counts']
            rec['validation_parent']=row
        else:
            raw=dict(x=batch['x'][...,-2616:])
            idx=old.ClipIndex(raw,d)
            assert idx.note==read(A4DIR/'smoke.json')['sampler']
            rec['sampler']=idx.note
            package={k:getattr(idx,k).cpu()for k in ('I','own','mode','inj')}
            rec['plan_hash']=private('train_plan',package)
        data=convert(m,batch)
        assert torch.allclose(data['x'][0,:32],compact(m,batch['x'][0,:32]),rtol=1e-4,atol=3e-5)
        short={k:v.cpu()for k,v in data.items()}
        h=private(key,short)
        rec[key]=dict(episodes=len(d['es']),windows=len(d['j']),valid=int(d['ok'].sum()),
            window_hash=item['windows_sha'],mask_hash=digest(d['ok']),label_hash=digest(d['goal']),
            original_cache=item['reference_cache'],added_features=item['side_hash'],cache_hash=h)
        print(key,rec[key],flush=True)
        del data,batch
    audit(s)
    save('preflight',rec)
    print('done',flush=True)

def split(sp):
    if sp=='test':
        assert (ROOT/'selection.json').exists()
        key=read(ROOT/'heldout_cache.json')['cache_hash']
    else:
        key=read(ROOT/'preflight.json')[sp]['cache_hash']
    p=ROOT/(sp+'.pt')
    assert sha(p)==key
    db={k:v.cuda()for k,v in load(p).items()}
    d=src.details(sp)
    assert np.array_equal(d['ok'],array(db['valid'])) and np.array_equal(d['goal'],array(db['target']))
    return db,d

class Plan(old.ClipIndex):
    def __init__(self):
        m=read(ROOT/'preflight.json');p=ROOT/'train_plan.pt'
        assert sha(p)==m['plan_hash']
        self.note=m['sampler']
        for k,v in load(p).items():setattr(self,k,v.cuda())
        assert digest(array(self.I))==self.note['index_sha']

if __name__=='__main__':preflight(Path(sys.argv[1]))
