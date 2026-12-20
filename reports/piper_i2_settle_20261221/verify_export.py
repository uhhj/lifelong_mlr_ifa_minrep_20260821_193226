"""Standalone offline transition export and reload. No device or console writes."""
from held import Held
from fixed_eval import *
from parent import decide
class Context(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.m=m.m;self.o=m.o;self.s=m.s
    def forward(self,x,f,t,mem,flags,geo):
        h=signs(mem,t,flags)
        z,v,_=self.m(geo,semantics(x),h[:,:8])
        base=z.softmax(1)
        rec=self.o(geo,h,base).softmax(1)
        p=base*(1.-rec[:,1:3].sum(1,keepdim=True))+torch.cat([torch.zeros_like(base[:,:3]),rec[:,1:3]],1)
        signal=x[:,-56:].view(-1,8,7)[:,:,6]*1.e3
        prev=mem[:,0]*.5
        confidence=self.s(signal,prev,flags[:,1]).softmax(1)
        normal,slip,secure=confidence.unbind(1)
        # Posterior redistribution acts on proposed motions, never on position feedback.
        mix=p*(1.-slip[:,None])+torch.stack([slip*0.,slip*0.,slip*0.,slip,slip*0.],1)
        w=((p[:,EMPTY]+rec[:,2])*normal+slip).square()*flags[:,0]
        remember=self.s.track(flags[:,2],confidence,prev,flags[:,1])
        holding=(1.-prev)*(mix[:,0]+mix[:,4])*(1.-w)*flags[:,0]
        return mix,v,w,flags[:,2].square()*flags[:,0],holding,remember
from sequence_fit import signs
class Restored(nn.Module):
    extra=1
    def __init__(self):
        super().__init__()
        files=read(D/'candidate.json')['artifacts']
        for name,path in [('net',D/'transition.pt'),('a',D/'held.pt'),('r',RETAIN)]:
            assert sha(path)==files[path.name]
            setattr(self,name,torch.jit.load(str(path),map_location='cuda').eval())
    def forward(self,x,f,t,mem,flags,geo):
        p,v,w,recent,hold,next_mem=self.net(x,f,t,mem,flags,geo)
        r,raw=self.a(x,f,t,mem,w,recent,hold)
        st,mode,out=self.r(x,f,t,mem,r,raw)
        marks=torch.maximum(flags[:,:2],torch.stack([(st[:,0]==0).float(),(st[:,0]==1).float()],1))
        flags2=torch.cat([marks,next_mem[:,None]],1)
        return st,mode,out,flags2,p,v,w
def export():
    seed(230);audit()
    m=Held().eval().requires_grad_(False)
    assert m.context_file=='held.pt'and sha(D/'held.pt')==read(D/'held_fit.json')['traced']
    s=Context(m).eval()
    b=frozen('val');a=examples('val')
    sample=tuple(to(v[:1]).contiguous()for v in [b['x'],b['f'],b['t'],b['before'],torch.zeros((1,3)),a['geo_all']])
    tr=torch.jit.freeze(torch.jit.trace(s,sample,check_trace=True).eval())
    path=D/'transition.pt';temp=D/'transition.tmp'
    tr.save(str(temp));temp.replace(path)
    artifacts={p.name:sha(p)for p in (STEADY,SUSTAIN,A23,RETAIN,D/'held.pt',path)}
    parents=['paired_best.pt','revisit_best.pt','context_key.pt','dual_key.pt','sequence.pt','distinct.pt',
                'ease.pt','semantic_key.pt','sense2.pt','held_key.pt']
    chain={k:sha(D/k)for k in parents}
    assert all(chain[k]==read(D/(base+'_fit.json'))[tag]for k,base,tag in [
        ('paired_best.pt','paired','model'),('revisit_best.pt','revisit','model'),('context_key.pt','context','sha'),
        ('dual_key.pt','dual','sha'),('sequence.pt','sequence','sha'),('distinct.pt','distinct','sha'),
        ('ease.pt','ease','sha'),('semantic_key.pt','semantic','sha'),('sense2.pt','sense2','sha'),('held_key.pt','held','sha')])
    meta=dict(artifacts=artifacts,training=chain,name='I2 Steady1440 + Settle-Held + Sustain1560',
         classifier='A23-13 + Retain-15 (frozen; transition context)',settings=dict(close=5,cube=30,open=55,duration=30,transport='pika_usb17'),
         step='held 27 / sense2 1458',offline_only=True,station=audit()['station'],
         modules=dict(transition=path.stat().st_size,conditioned_head=(D/'held.pt').stat().st_size),
         phase=['Steady before first 5','learned seating, loading and recovery with soft Sustain weight','Sustain'],
         provenance=dict(motion=read(D/'motion_pick.json'),initial=sha(D/'selection.json'),revision=sha(D/'revision.json')))
    save('candidate.json',meta);log('written',meta['name'])
@torch.inference_mode()
def verify():
    seed(231);audit();m=Restored().eval()
    stat=[]
    for i in range(5):
        b=field(i);old=decisions(i,'held_');z,variants=candidate(b,m)
        chk=old['model'];q=variants['contact'][0]
        for k in ['before','code','route','active']:assert torch.equal(z[k],chk[k]),(i,k)
        a=arr(old['directions']['contact'])
        err=float(np.max(np.linalg.norm(pos(q)-pos(a),axis=1)))
        dz=float((z['raw']-chk['raw']).abs().max())
        assert err<.001 and dz<.002
        stat.append(dict(rows=len(q),max_mm=err,logits=dz,identical_jaw=len(q)))
        log(i,stat[-1])
    ref={}
    for sp in ['val','test','train']:
        s,z=demo_scores(sp,m)
        if sp!='train':assert s['edges']==read(D/('held_chrono_'+sp+'.json'))['edges']
        ref[sp]={k:s[k]for k in ('n','changes','early_samples','unchanged','approach_equal','phase_diff')}
        log(sp,ref[sp])
    save('reload.json',dict(audit=audit(),field=stat,demo=ref,manifest=sha(D/'candidate.json'),
          mb=torch.cuda.max_memory_reserved()//2**20))
    log('PASS')
if __name__=='__main__':
    if 'check'not in sys.argv:export()
    verify()
