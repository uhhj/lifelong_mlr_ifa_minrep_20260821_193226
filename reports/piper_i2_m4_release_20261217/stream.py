"""Stateful M4 offline inference. No station configuration writes or actuator interface."""
from m4 import *
from contact import context,contact_net
import runner
from collections import deque
class M4:
    def __init__(self):
        self.base=runner.load_policy(runner.PROFILES[key])
        self.norm,self.head=load_head()
        self.params=rd(here/'m4_selection.json')['params']
        weights=torch.load(here/'contact.pt',weights_only=True,map_location='cpu')
        self.contact=contact_net(weights['0.weight'].shape[1])
        self.contact.load_state_dict(weights)
        self.contact.eval()
        self.reset()
    def reset(self):
        self.base.reset_history()
        self.low=float('inf')
        self.widths=deque(maxlen=5)
        self.prev=0.
        self.original=None
    def acknowledge(self,offset):
        # Track the internal frozen expert's past only at offsets actually used.
        self.base.post.close_history.append(bool(self.original[offset]))
    @torch.inference_mode()
    def predict_block(self,frames,st,q):
        net=self.base
        net.rows=st
        def decode(pair):
            return pair[0].cpu().numpy().astype(float),pair[1].cpu().numpy().copy()
        fr=decode(net.branch(net,frames[None],st))
        ba=decode(net.branch(net.post,frames[None],st))
        row=net.memory.observe(frames,q,net.params)
        net.cube.history=deque(net.post.close_history,maxlen=48)
        tail=net.cube.tail
        rel0,_,z0=net.cube.infer(frames,q,st,dict(row,post=0.),fr,ba,net.mix)
        net.cube.tail=tail
        rel,self.original,z1=net.cube.infer(frames,q,st,row,fr,ba,net.mix)
        x,R=fk(q[None,:6].astype(float))
        track=fk(st[:,:6].astype(float))[0]
        v=x-track[:1]
        self.low=min(self.low,track[:,1].min())
        self.widths.append(st[:,6].min())
        low=np.array([self.low])
        cov=context(st[None].astype(float),x,v,low,np.array([min(self.widths)]))
        h=self.contact(torch.tensor(cov,dtype=torch.float32))
        kind=h[:,:3].softmax(1).numpy().astype(float)[0]
        delivery=float(h[0,3].sigmoid())
        data=features(x,v,st[None,:,6].astype(float),low,screen(frames[-1,1])[None])
        normalized=(data-self.norm['center'])/self.norm['scale']
        prob=expit(self.head(torch.tensor(normalized,dtype=torch.float32)).numpy()[0,:8]).astype(float)*delivery
        weight,power,mem=self.params
        value=prob**power
        fused=value+(1-value)*(.32+.4*np.exp(-np.arange(8)/2))*self.prev+mem*(value.mean()-value)*.3
        self.prev=fused[-1]
        pack=dict(st=st[None],q=q[None])
        use=fused*weight*holding(pack)[0]
        free=(kind[1]+kind[2])**4
        empty=kind[2]**3
        score=(z1['score']+free*(z0['score']-z1['score']))*(1-use)*(1-empty)
        raw=solve(q[:6],rel)
        arm=raw+free*(solve(q[:6],rel0)-raw)
        delta=(np.arange(1,9)[:,None]/8*recover(pack)[0]*.42)@R[0]
        retry=solve(q[:6],np.c_[delta,np.zeros_like(delta)])
        arm=raw+.65*(arm+empty*(retry-arm)-raw)
        return np.c_[arm,np.where(score>.5,5.,55.)]
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.23)
    net=M4()
    aux=load_head()
    rows={}
    for k in fieldkeys+list(range(58,66)):
        net.reset()
        pack=episode(k)
        gold=mix(pack,infer(aux,pack),np.load(here/f'front{k}.npy'),net.params)
        errors=[]
        steps=0
        for j,(i,frames,st,q,hit,ref,t)in enumerate(series(k)):
            pred=net.predict_block(frames,st,q)
            errors.append(np.max(abs(pred[:,:6]-gold['joints'][j])))
            assert np.array_equal(pred[:,6],np.where(gold['closed'][j],5,55)),(k,i)
            for off in hit:net.acknowledge(off)
            steps+=len(hit)
        rows[k]=dict(steps=steps,max_rad=float(max(errors)),grip_differences=0)
        print(k,rows[k],flush=True)
        assert max(errors)<1e-5
    dump('stream.json',rows)
