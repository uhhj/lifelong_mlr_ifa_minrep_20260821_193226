"""Frozen dual-view features. Run in a private offline analysis directory."""
import sys,json,time,os,cv2
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
D=Path(__file__).resolve().parent
T=D.parents[1]
R=D.parent/'mlr_ifa_b1_i1_drawer_20261214'
sys.path.insert(0,str(R))
from pi_policy import Policy,seed
from inputs import CACHE,NAMES,read,sha
from samples import Sources
cv2.setNumThreads(1)
files=["20261216_223711_2920320_B1-MLR-IFA-E31-20261216","20261216_223833_2920737_B1-MLR-IFA-E31-20261216","20261216_224004_2921163_I1-MLR-IFA-E31-20261216","20261216_224325_2922154_I1-MLR-IFA-E31-20261216","20261216_224508_2922595_B3-MLR-IFA-E4-20261216","20261216_224628_2922951_B3-MLR-IFA-E7-20261216","20261216_225505_2925371_B3-MLR-IFA-E100-20261216","20261216_225817_2926162_B3-MLR-IFA-E100-20261216","20261216_225932_2926537_B3-MLR-IFA-E100-20261216","20261216_230028_2926760_B3-MLR-IFA-E100-20261216","20261216_230138_2927039_B3-MLR-IFA-E10-20261216","20261216_230245_2927311_B3-MLR-IFA-E10-20261216","20261216_230400_2927616_B3-MLR-IFA-E10-20261216"]
def rows(path):
    return [json.loads(a) for a in path.read_bytes().splitlines()]
def field(i):
    folder=T/'policy_runs'/files[i-1]
    r=rows(folder.with_suffix('.jsonl'))
    x=[a for a in r if a['event']=='prediction' and a.get('mode')=='execute']
    h={a['stamp']:a for a in rows(folder/'inputs.jsonl') if a['mode_at_query']=='execute'}
    pics={}
    states=[]
    ids=[]
    for a in x:
        w=h[a['stamp']]
        ids.append([pics.setdefault(v['images']['model'],len(pics)) for v in w['window']])
        states.append(w['plan']['state_rows'])
    def decode(n):
        rgb=cv2.cvtColor(cv2.imread(str(folder/n)),cv2.COLOR_BGR2RGB)
        return np.stack(np.split(rgb,2,axis=1)).transpose(0,3,1,2)
    imgs=np.stack([decode(p)for p in pics])
    state=np.array(states,dtype=np.float32)
    ref=np.array([a['p'] for a in x])
    return np.asarray(ids),imgs,state,ref
@torch.no_grad()
def compute(net,k,idx,img,q):
    def encode(rgb):
        x=rgb.flatten(0,1).float()/255.
        for sz in [128,224]:
            x=F.interpolate(x,(sz,sz),mode='bilinear',align_corners=False,antialias=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return net.vision(pixel_values=(x-net.mean)/net.std).pooler_output.view(-1,2,768)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        lang=net.text(input_ids=net.ids,attention_mask=net.attention).pooler_output[k:k+1]
    used,reverse=np.unique(idx,return_inverse=True)
    rev=torch.as_tensor(reverse.reshape(idx.shape),device='cuda')
    v=torch.cat([encode(torch.from_numpy(img[used[l:l+48]]).cuda())for l in range(0,len(used),48)])
    parts=[]
    pred=[]
    for h in range(0,len(idx),96):
        j=rev[h:h+96]
        b=len(j)
        z=lang.expand(b,-1)
        state=torch.tensor(q[h:h+b],dtype=torch.float32,device='cuda')
        state[:,:,6]*=.001
        with torch.autocast('cuda',dtype=torch.bfloat16):
            visual=net.image_proj(v[j])
            visual=visual*(1+net.film_scale(z)[:,None,None])+net.film_shift(z)[:,None,None]
            st=net.state_encoder(state)
            st=st*(1+net.state_scale(z)[:,None])+net.state_shift(z)[:,None]
            tokens=torch.cat([z[:,None,None].expand(-1,8,1,-1),visual,st[:,:,None]],2)
            f=net.temporal_transformer(tokens.flatten(1,2)).view(b,8,4,-1)[:,-1,0]
        mu,_,logit=net.policy_head.forward_fn(f.float())
        y=mu[torch.arange(b),logit.argmax(1)]
        pred.append(y.cpu().numpy())
        parts.append(torch.cat([f.float(),visual[:,-1].flatten(1).float(),(visual[:,-1]-visual[:,0]).flatten(1).float()],1).half().cpu().numpy())
    return np.vstack(parts),np.vstack(pred)
def save(name,**kw):
    with open(D/(name+'.tmp'),'wb') as f: np.savez(f,**kw)
    os.replace(D/(name+'.tmp'),D/(name+'.npz'))
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.40)
    cfg=read(R/'run_config.json')
    seed(cfg['seed'])
    data=Sources(False)
    net=Policy(cfg,checkpoint=False).cuda().eval().requires_grad_(False)
    W=np.load(R/'windows.npz')
    assert sha(R/'windows.npz')==read(R/'index.json')['index_sha']
    proof=read(D.parent/'mlr_val24_first_20261216_0781phqq/inventory.json')
    for epoch,ks in [(31,[0,1]),(100,[2]),(10,[2]),(4,[2]),(7,[2])]:
        cp=R/f'ep{epoch-1:03d}.pt'
        sig=sha(cp)
        assert sig==proof['checkpoints'][cp.name]
        ck=torch.load(cp,map_location='cpu',weights_only=True,mmap=True)
        assert ck['epoch_index']+1==epoch and ck['cfg']==cfg
        with torch.no_grad():
            for name,p in ck['params'].items():
                net.get_parameter(name).copy_(p)
        for k in ks:
            task=NAMES[k]
            name=f'{task}_{epoch}'
            if (D/(name+'.npz')).exists():continue
            print('starting',name,time.ctime())
            splits=[W[task+'_'+s] for s in ('train','val','test')]
            idx=np.vstack(splits)
            q,a,valid=data.meta[k]
            # Only copy referenced frames in batches, including premotion windows.
            class Images:
                def __getitem__(self,inds):
                    x,pre=data.im[k]
                    return np.stack([x[j] if j<len(x) else pre[j-len(x)] for j in inds])
            feat,delta=compute(net,k,idx,Images(),q[idx])
            assert np.isfinite(feat).all() and np.isfinite(delta).all()
            for i in range(1,14):
                if files[i-1].split('_')[-1].split('-')[0]!=task:continue
                w,img,state,ref=field(i)
                fv,dd=compute(net,k,w,img,state)
                est=state[:,-1]+dd*data.unit
                save(name+f'_run{i}',features=fv,q=state[:,-1],pred=est,reference=ref)
                if f'-E{epoch}-' in files[i-1]:
                    print('original',i,len(fv),np.mean(abs(est-ref),0),np.mean((est[:,6]<50)==(ref[:,6]<50)))
            assert sig==sha(cp)
            save(name,features=feat,pred=q[idx[:,-1]]+delta*data.unit,idx=idx[:,-1],splits=np.array(list(map(len,splits))),sha=sig)
            print('saved',name,feat.shape,time.ctime(),torch.cuda.max_memory_allocated())
    print('complete')
