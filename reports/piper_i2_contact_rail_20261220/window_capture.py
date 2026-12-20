"""Recompute original predictions and the unchanged A23 path on archived RGB only."""
from scaled_input import *
from ready_predictor import I2Ready
from reencode import Recorded,cache as previous_cache

def profile():
    p=copy.deepcopy(P)
    p['checkpoint']=ORIGINAL.relative_to(WORK).as_posix()
    p['sha256']=DIGEST
    return p

class MotionInput:
    """Re-use the task, visual tokens and frozen trunk. Transform only motion state."""
    def __init__(self,core):
        self.core=core
        self.center=ref()
        net=core.net
        self.z=net.text.output.pooler_output[core.tag]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            self.gain=1+net.state_scale(self.z)[:,None]
            self.bias=net.state_shift(self.z)[:,None]
    def forward(self,plan):
        q=self.core.obs.clone()
        vis=self.core.visual.view(1,8,2,512)
        if plan!='original':
            raw=q[:,:,6]*1000.
            q[:,:,6]=adjust(raw,*MODES[plan],self.center)
        net=self.core.net
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=net.state_encoder(q)*self.gain+self.bias
            tokens=torch.cat([self.z[:,None,None].expand(-1,8,1,-1),vis,a[:,:,None]],2)
            return net.temporal_transformer(tokens.flatten(1,2))[:,-4].float()
    def build(self):
        self.outputs={};self.graphs={}
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for name in MODES:
                for _ in range(3):self.forward(name)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    self.outputs[name]=self.forward(name)
                self.graphs[name]=g
        torch.cuda.current_stream().wait_stream(stream)
    def collect(self):
        for g in self.graphs.values():g.replay()
        return torch.cat(list(self.outputs.values())).clone()

@torch.inference_mode()
def capture(short):
    prep()
    cfg=profile()
    model=I2Ready(cfg)
    unit=MotionInput(model.core)
    unit.build()
    audit=[]
    for i,(_,h,w,n)in enumerate(SOURCES):
        rec=Recorded(i)
        model.reset_history()
        old=previous_cache('centered',i)
        assert sha(PRIOR/('private_centered_%d.pt'%i))==priv('centered_reproduction')['replay']['centered'][i]['hash']
        values=[];zs=[];visual=[];obs=[];base=[]
        logits=[];stage=[];mix=[]
        for j in range(n if not short else min(n,7)):
            x=rec.payload(j)
            target=model.predict_window(*x)
            trace=model.trace
            assert trace['ready'] and not trace['missing_state_indices']
            values.append(target)
            base.append(model.core.latent.clone())
            zs.append(unit.collect())
            logits.append(trace['jaw_logits']);stage.append(trace['m6_stage']);mix.append(trace['component'])
            visual.append(model.core.visual.half().clone());obs.append(model.core.obs.clone())
        got=torch.as_tensor(values,dtype=torch.float64)
        a=torch.cat(base).cpu()
        ff=torch.stack(zs).cpu()
        count=len(got)
        err=float(abs(got-old['p'][:count]).max())
        le=float(abs(a-ff[:,0]).max())
        print('record',i,count,'prediction',err,'recompute',le,flush=True)
        assert err==0 and le==0
        assert torch.equal(a,old['z'][:count])
        assert torch.equal(torch.as_tensor(logits,dtype=torch.float64),old['logits'][:count])
        assert torch.equal(torch.tensor(stage),old['phase'][:count]) and torch.equal(torch.tensor(mix),old['component'][:count])
        if short:break
        body=dict(v=torch.cat(visual).cpu(),q=torch.cat(obs).cpu(),groups={k:ff[:,j].contiguous() for j,k in enumerate(MODES)},log=h,input=w)
        tag='captured_%d'%i
        savept(tag,body)
        audit.append(dict(trial=i,n=n,source=h,inputs=w,weight=DIGEST,arm_error=err,latent_error=le,
                      jaw_equal=True,stage_equal=True,features=sha(OUT/(tag+'.pt'))))
    assert clean()
    if not short:
        save('capture',dict(items=audit,arithmetic='native_tf32',views=2,frames=8,original_jaw=JAW_HASH,
            script=sha(Path(__file__)),peak_mib=torch.cuda.max_memory_reserved()//1048576,at=clock()))
    print('PASS',flush=True)

def frozen(i):
    p=OUT/('captured_%d.pt'%i)
    assert sha(p)==val('capture')['items'][i]['features']
    b=load(p)
    assert b['log']==SOURCES[i][1] and b['input']==SOURCES[i][2]
    return b
if __name__=='__main__':capture('--smoke'in sys.argv)
