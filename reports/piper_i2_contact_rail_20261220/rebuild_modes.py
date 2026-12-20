"""Native single-observation motion tokens for the alternate coordinates."""
from window_capture import *
from fine_input import POWER,coordinate
class WidthMotion(MotionInput):
    def __init__(self,core,names):
        super().__init__(core)
        self.scale=val('fine')['parameters']['opening']
        self.names=names
    def forward(self,name):
        if name in MODES:return super().forward(name)
        q=self.core.obs.clone()
        raw=q[:,:,6]*1000.
        q[:,:,6]=coordinate(raw,*POWER[name],self.scale)*1000.*.001
        vis=self.core.visual.view(1,8,2,512)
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
            for name in self.names:
                for _ in range(3):self.forward(name)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    self.outputs[name]=self.forward(name)
                self.graphs[name]=g
        torch.cuda.current_stream().wait_stream(stream)

def wider(i):
    p=OUT/('low_%d.pt'%i)
    assert sha(p)==val('low_capture')['items'][i]['hash']
    return load(p)
@torch.inference_mode()
def run():
    prep()
    m=I2Ready(profile())
    unit=WidthMotion(m.core,['original',*POWER])
    unit.build()
    data=[]
    for i in range(6):
        b=frozen(i)
        values=[]
        q=b['q'].cuda()
        v=b['v'].cuda()
        for j in range(len(v)):
            m.core.obs.copy_(q[j:j+1])
            m.core.visual.copy_(v[j:j+1])
            values.append(unit.collect())
        arr=torch.stack(values).cpu()
        err=float((arr[:,0]-b['groups']['original']).abs().max())
        print(i,tuple(arr.shape),err,flush=True)
        assert err==0 and torch.isfinite(arr).all()
        result={k:arr[:,j+1].contiguous()for j,k in enumerate(POWER)}
        key='low_%d'%i
        savept(key,result)
        data.append(dict(n=len(arr),error=err,hash=sha(OUT/(key+'.pt')),source=val('capture')['items'][i]['features']))
    assert clean()
    save('low_capture',dict(items=data,parameters=val('fine')['parameters'],at=clock(),station_ok=clean(),script=sha(Path(__file__))))
    print('PASS',flush=True)
if __name__=='__main__':run()
