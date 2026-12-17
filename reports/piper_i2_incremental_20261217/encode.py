"""Frozen E10 PiPER feature export. No policy, hardware or source writes."""
from registry import *
import pi_policy as pp
from pi_policy import torch,nn,F,seed,Policy
from samples import Sources
PROMPT='pull the drawer open by its handle, put the wooden block inside, and close the drawer'
CFG=read(ROOT/'run_config.json')
def model():
    assert sha(ROOT/'ep009.pt')==PARENT
    pp.TASKS=TASKS+[PROMPT]
    net=Policy(CFG,checkpoint=False)
    ck=torch.load(ROOT/'ep009.pt',map_location='cpu',weights_only=True,mmap=True)
    assert ck['cfg']==CFG and ck['epoch_index']==9 and ck['updates']==26960
    params={k:p for k,p in net.named_parameters() if p.requires_grad}
    assert set(ck['params'])==set(params)
    with torch.no_grad():
        for k,p in params.items():
            assert torch.isfinite(ck['params'][k]).all()
            p.copy_(ck['params'][k])
    net.requires_grad_(False)
    return net.cuda().eval()

def load_data(k,sp):
    name=TASK_NAMES[k]
    c=CACHES[k]
    z=np.load(OUT/'windows.npz')
    ids=z[name+'_'+sp]
    j=ids[:,-1]
    q,a,v=[np.load(c/(s+'.npy'))for s in ('state','command','gripper_valid')]
    q=np.vstack([q,z[name+'_extra']])
    goal=(a[j]-q[j])/np.array(CFG['input']['action_units'],dtype=np.float32)
    goal[~v[j],6]=0
    return ids,q,goal,v[j]
def part(k,sp):return OUT/(TASK_NAMES[k]+'_'+sp+'.pt')
def prep(net,rgb):
    x=rgb.float()/255.
    for n in (128,224):
        x=F.interpolate(x,size=(n,n),mode='bilinear',align_corners=False,antialias=True)
    return (x-net.mean)/net.std

@torch.no_grad()
def export(net,k,sp):
    ids,q,y,m=load_data(k,sp)
    im,pr=[np.load(CACHES[k]/(n+'.npy'),mmap_mode='r').reshape(-1,2,3,144,192) for n in ['images','prefix']]
    n=len(im)
    used,restore=np.unique(ids.ravel(),return_inverse=True)
    assert np.array_equal(used[restore].reshape(ids.shape),ids)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=net.text(input_ids=net.ids,attention_mask=net.attention).pooler_output[k]
        scale=net.film_scale(z[None])
        shift=net.film_shift(z[None])
        v=[]
        for ix in range(0,len(used),96):
            rows=used[ix:ix+96]
            rgb=np.concatenate([im[rows[rows<n]],pr[rows[rows>=n]-n]],0)
            x=prep(net,torch.from_numpy(rgb).cuda().flatten(0,1))
            a=net.image_proj(net.vision(pixel_values=x).pooler_output)
            v.append((a*(1+scale)+shift).reshape(-1,2,512))
        v=torch.cat(v)
        state=torch.tensor(q[used],device='cuda')
        state[:,6]*=.001
        st=net.state_encoder(state)
        st=st*(1+net.state_scale(z[None]))+net.state_shift(z[None])
        base=torch.cat([z[None,None].expand(len(st),1,-1),v,st[:,None]],1)
    base=base.float()
    assert base.shape==(len(used),4,512) and torch.isfinite(base).all()
    index=torch.tensor(restore.reshape(-1,8)).long()
    sample=dict(feature=base.cpu(),index=index,actions=torch.from_numpy(y),mask=torch.from_numpy(m))
    # Independent complete image-to-distribution check on ten natural windows.
    check=np.linspace(0,len(ids)-1,10).astype(int)
    inp=np.stack([[im[j] if j<n else pr[j-n]for j in w]for w in ids[check]])
    obs=q[ids[check]].copy()
    obs[:,:,6]*=.001
    out=net(torch.tensor(inp,device='cuda'),torch.tensor(obs,device='cuda'),torch.full((10,),k,device='cuda'))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        feat=net.temporal_transformer(base[index[check]].flatten(1,2))[:,-4]
    other=net.policy_head(feat.float())
    diff=float((out.mean-other.mean).abs().max())
    fn=part(k,sp)
    torch.save(sample,fn.with_suffix('.part'))
    os.replace(fn.with_suffix('.part'),fn)
    return dict(windows=len(ids),unique_frames=len(used),masked=int((~m).sum()),outside=(abs(y)>1).sum(0).tolist(),
                parity_max=diff,sha256=sha(fn))
if __name__=='__main__':
    seed(42)
    torch.cuda.set_per_process_memory_fraction(.78)
    assert sha(OUT/'windows.npz')==read(OUT/'index.json')['index_sha']
    net=model()
    print('parent loaded',net.ids.shape,flush=True)
    report={}
    for sp in ['train','val']:
        for k in [3,0,1,2]:
            name=part(k,sp).stem
            t=time.time()
            val=export(net,k,sp)
            print(name,val,round(time.time()-t,1),flush=True)
            report[name]=val
            save('export.json',report)
    save('encoder.json',dict(parent=PARENT,prompt=PROMPT,units=CFG['input']['action_units'],peak_mib=int(torch.cuda.max_memory_reserved()/1048576),code=sha(Path(__file__)),export=sha(OUT/'export.json')))
