"""Replay the smooth current aperture signal on the same archived observations."""
from recent_input import RECENT,signal
from rebuild_modes import *
class NowMotion(WidthMotion):
    def forward(self,name):
        if name in MODES:return super().forward(name)
        q=self.core.obs.clone()
        raw=q[:,:,6]*1000.
        q[:,:,6]=signal(raw,RECENT[name],self.scale)*1000.*.001
        vis=self.core.visual.view(1,8,2,512)
        net=self.core.net
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=net.state_encoder(q)*self.gain+self.bias
            tokens=torch.cat([self.z[:,None,None].expand(-1,8,1,-1),vis,a[:,:,None]],2)
            return net.temporal_transformer(tokens.flatten(1,2))[:,-4].float()
def recent_z(i):
    p=OUT/('current_%d.pt'%i)
    assert sha(p)==val('current_capture')['items'][i]['hash']
    return load(p)
@torch.inference_mode()
def run():
    prep()
    m=I2Ready(profile())
    unit=NowMotion(m.core,['original',*RECENT])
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
        result={k:arr[:,j+1].contiguous()for j,k in enumerate(RECENT)}
        key='current_%d'%i
        savept(key,result)
        data.append(dict(n=len(arr),error=err,hash=sha(OUT/(key+'.pt')),source=val('capture')['items'][i]['features']))
    assert clean()
    save('current_capture',dict(items=data,parameters=RECENT,scale=unit.scale,at=clock(),station_ok=clean(),script=sha(Path(__file__))))
    print('PASS',flush=True)
if __name__=='__main__':run()
