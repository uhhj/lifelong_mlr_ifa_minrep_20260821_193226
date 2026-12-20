"""Width coordinates for the motion decoder. No input clipping or event decision."""
from contact_bank import *
# All units map continuously. The median reference uses training demonstrations only.
MODES={'original':('metres',0.),'affine':('scale',.08),'relative':('relative',1.),'detail':('relative',2.4)}
def ref():
    return float(val('ledger')['split']['train']['distribution']['0']['width'][3])
def adjust(w,kind,gain,center):
    old=w*.001
    if kind=='metres':return old
    if kind=='scale':return old+(w-center)*gain
    assert kind=='relative'
    return old+gain*(w-center)/torch.sqrt(w.square()+(center*.35)**2)
class Encode:
    def __init__(self,net):
        self.enc,scale,bias=state_layers()
        self.net=net
        self.center=ref()
        self.lang=inc.cached(3,'train')['feature'][:1,0].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            self.gain=(1+scale(self.lang)).reshape(1,1,-1)
            self.bias=bias(self.lang).reshape(1,1,-1)
    def tokens(self,q,vis,spec):
        v=q.clone()
        v[:,:,6]=adjust(q[:,:,6],*spec,self.center)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            state=(self.enc(v)*self.gain+self.bias).float()
            z=torch.cat([self.lang[None,None].expand(len(q),8,1,512),vis.float().view(-1,8,2,512),state[:,:,None]],2)
        return z.flatten(1,2)
    def __call__(self,q,vis,spec):
        z=self.tokens(q,vis,spec)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.net.temporal_transformer(z)[:,-4].float()

def cache_z(sp,name):
    p=OUT/(sp+'_z_'+name+'.pt')
    assert sha(p)==val(sp+'_z_'+name)['hash']
    return load(p)
@torch.inference_mode()
def build(enc,sp,names):
    batch=load_bank(sp)
    images=load_bank(sp,True).cuda()
    source=batch['row'].cuda();q=batch['h'].cuda()
    n=len(images)
    for name in names:
        t=time.monotonic()
        out=[]
        for i in range(0,len(q),128):
            part=slice(i,i+128)
            out.append(enc(q[part],images[source[part]],MODES[name]).cpu())
        y=torch.cat(out)
        assert y.shape==(len(source),512) and torch.isfinite(y).all()
        diff=(y[:n]-batch['original']).norm(dim=1)
        metrics=dict(n=len(y),center=ref(),kind=MODES[name],split=sp,
              against_original=stats(numpy(diff)),elapsed=rnd(time.monotonic()-t))
        if sp!='test':
            lo=y[batch['typ']==AUG_OFF];hi=y[batch['typ']==AUG_ON]
            age=batch['age'][batch['typ']==AUG_ON]
            dist=(hi-lo).norm(dim=1)
            metrics['by_age']=[rnd(dist[age==i].median().item(),6)for i in range(1,9)]
            metrics['different']=int((dist>0).sum())
            metrics['pairs']=len(lo)
        if name=='original':
            # Use the exact archived native features for teacher targets.
            y[:n]=batch['original']
        tag=sp+'_z_'+name
        savept(tag,y)
        metrics['hash']=sha(OUT/(tag+'.pt'))
        save(tag,metrics)
        print(sp,name,metrics.get('by_age'),metrics['against_original'][3],metrics['elapsed'],flush=True)

def evidence(names):
    tab={}
    info={}
    for sp in ['train','val']:
        bank=load_bank(sp)
        k=bank['variant']==1
        lo=(bank['typ']==AUG_OFF)&k
        hi=(bank['typ']==AUG_ON)&k
        info[sp]=(lo,hi)
    for name in names:
        row=[]
        for sp in ['train','val']:
            z=cache_z(sp,name)
            a,b=info[sp]
            row.append([numpy(z[k]).astype(float)for k in [a,b]])
        xx=np.vstack(row[0]);d=xx.mean(0);xx-=d
        y=np.repeat([-1.,1.],len(xx)//2)
        mat=xx.T@xx
        w=np.linalg.solve(mat+.001*mat.trace()*np.eye(len(mat))/512,xx.T@y)
        p,q=[(v-d)@w for v in row[1]]
        tab[name]=dict(count=len(p),negative=int((p<0).sum()),positive=int((q>0).sum()),
            paired=int(((p<0)&(q>0)).sum()),fraction=rnd(((p<0).mean()+(q>0).mean())/2,5))
    print('probe',tab,flush=True)
    return tab
@torch.inference_mode()
def main(names):
    prep()
    net=model()
    enc=Encode(net)
    for sp in ('val','train'):build(enc,sp,names)
    scores=evidence(names)
    assert clean()
    save('encoding',dict(methods=MODES,center=ref(),probe=scores,
       data={sp:{n:val(sp+'_z_'+n) for n in names}for sp in ['train','val']},
       source=sha(Path(__file__)),station_ok=clean()))
    print('PASS',flush=True)
if __name__=='__main__':main(list(MODES))
