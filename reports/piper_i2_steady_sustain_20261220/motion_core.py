"""Re-evaluate both frozen MLR+IFA experts with the deployment precision for each state history."""
from staged_replay import *
from archive_features import snapshot
from recode import Trunk
from sustain_predictor import geometry,rotation
def cgraph(fn):
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):fn()
    torch.cuda.current_stream().wait_stream(stream)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):x=fn()
    return g,x
class Experts:
    @torch.inference_mode()
    def __init__(self):
        self.m,self.head=snapshot()
        self.norm=self.m.first.phase.norm
        self.g,self.o=cgraph(self.features)
        self.finger=torch.empty((1,512),device='cuda')
        self.gf,self.out=cgraph(lambda:self.m.core.net.policy_head(self.finger))
    def features(self):
        m=self.m
        net=m.core.net
        vis=m.core.visual.view(1,8,2,512)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            fb=net.state_encoder(m.core.obs)*m.gain+m.bias
            tok=torch.cat((m.z[:,None,None].expand(-1,8,1,-1),vis,fb[:,:,None]),2)
            z=net.temporal_transformer(tok.flatten(1,2))[:,-4].float()
        return z,self.head(z),m.arm()
    @torch.inference_mode()
    def pair(self,v,history):
        a=self.m
        out=[]
        for y,t in zip(v.split(1),go(history).split(1)):
            a.core.visual.copy_(y);a.core.obs.copy_(t)
            self.g.replay()
            out.append(torch.cat(self.o,1))
        z=torch.cat(out).cpu()
        st,z2=z[:,512:520],z[:,520:]
        h=history.astype(float)
        x=geometry(h,a.sensor['constants'],(12.7,3.76,1.02,10.))
        adjusted=z2+torch.as_tensor(x@a.matrix[:x.shape[1]],dtype=z2.dtype)
        u=[]
        for row in adjusted.cuda().split(1):
            self.finger.copy_(row)
            self.gf.replay()
            u.append(self.out.clone())
        raw=torch.cat(u).cpu().numpy()
        q=h[:,-1,:6]
        pos1=fk(q)[0]
        pos2=fk(q[:,None]+np.eye(6)[None]*1.e-5)[0]
        J=((pos2-pos1[:,None])/1.e-5).transpose(0,2,1)
        R=rotation(J,a.meta['axis'],np.asarray(a.meta['reference'],float))
        goal=q+(R@(raw[:,:6]*a.units)[:,:,None])[:,:,0]
        old=q+st[:,:6].numpy()*a.units
        return old,goal,z[:,:512]
    def renew(self,b,index,history,visual):
        st,su,temporal=self.pair(visual,history)
        x=b['x'][index].clone()
        f=b['stage'][index].clone()
        # Keep the exact archived version wherever history is unchanged.
        changed=np.any(arr(x[:,-56:])!=history.reshape(-1,56),1)
        if changed.any():
            ff=Trunk.stage(self,arr(f[changed]),history[changed])
            f[changed]=torch.as_tensor(ff)
            x[changed,1536:1542]=f[changed,:6]
            x[changed,1542:2054]=temporal[changed]
            x[changed,-56:]=torch.from_numpy(history[changed].reshape(-1,56))
        if (~changed).any():
            assert torch.equal(temporal[~changed],b['x'][index[~changed],1542:2054])
            assert np.max(abs(st[~changed]-arr(b['steady'][index[~changed]])))<1.e-9
            assert np.max(abs(su[~changed]-arr(b['sustain'][index[~changed]])))<1.e-9
        return st,su,x,f
@torch.inference_mode()
def check():
    seed();audit()
    m=Experts()
    for i in [0,7]:
        b=archive(i)
        j=np.arange(len(b['q']))
        q=arr(b['x'][:,-56:]).reshape(-1,8,7)
        st,su,t=m.pair(go(b['visual']),q)
        e=[float((t-b['x'][:,1542:2054]).abs().max()),np.max(abs(st-arr(b['steady']))),np.max(abs(su-arr(b['sustain'])))]
        print(i,len(j),e)
        assert max(e)<1.e-9
    print('PASS')
if __name__=='__main__':check()
