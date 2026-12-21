"""Private inference worker: schedule visual encoding first. Copy both action readouts and context back together."""
from fast import *
from ready_predictor import sight,cube,repair
from settle_predictor import SettleHeld,align_states,bands,geom,measurement,decision,solve,jac,PHASES
from sustain_predictor import physical,geometry

class Prefix:
 @torch.inference_mode()
 def __init__(self,m):
    self.bias=torch.zeros((1,512),device='cuda')
    self.buf=torch.empty((1,1686+65+512),pin_memory=True)
    self.rgb=torch.empty_like(m.core.rgb,device='cpu',pin_memory=True)
    self.obs=torch.empty_like(m.core.obs,device='cpu',pin_memory=True)
    f=m.first
    m.packed=self
    def pack():
        pull=m.core.net.policy_head(m.embedding+self.bias)
        approach=m.approach(m.core.latent)
        vec=m.owner.inputs()[0]
        return torch.cat([m.core.values,approach,pull,f.outputs[1],m.context.latest,vec],1)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):pack()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):self.output=pack()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    self.host=torch.empty_like(self.output,device='cpu',pin_memory=True)
    self.aux=torch.empty_like(self.buf,device='cuda')
 @staticmethod
 @torch.inference_mode()
 def predict_window(m,pixels,query,stamps,sequences):
    if len(stamps)!=8 or not hasattr(m,'packed'):
        return SettleHeld.predict_window(m,pixels,query,stamps,sequences)
    f=m.first;u=m.core;w=m.packed
    if f.session!=query['execution']:
        m.reset_history()
        f.session=query['execution']
    u.history.clear();u.history.extend(stamps)
    prev=u.previous_frames;current={}
    n=0;route=u.schedule.numpy();route.fill(0)
    for t,pair in enumerate(sequences):
        for v in range(2):
            i=2*t+v;im=pixels[t,v];k=(v,pair[v]);old=prev.get(k)
            if old is not None and np.array_equal(im,old[1]):
                route[16+i]=old[0];current[k]=(i,old[1])
            else:
                route[n]=i;route[16+i]=16+n;current[k]=(i,im.copy());n+=1
    u.previous_frames=current
    rows,miss=align_states(stamps,query['state_rows'])
    state=rows.copy();state[:,6]*=.001
    src=pixels.transpose(0,1,4,2,3)
    np.copyto(w.rgb.numpy()[0],src);np.copyto(w.obs.numpy()[0],state)
    u.net.vision.indices.copy_(u.schedule,non_blocking=True)
    u.rgb.copy_(w.rgb,non_blocking=True);u.obs.copy_(w.obs,non_blocking=True)
    u.graphs[next(k for k in u.graphs if k>=n)].replay()
    h=f.phase
    if f.origin is None:
        f.origin=stamps[-1]
        pts=np.stack([cube.top(v[0])for v in src])
        good=pts[np.isfinite(pts).all(1)]
        h.uv=np.median(good,axis=0) if len(good)else h.norm['uv']
    goal=(cube.design(h.uv[None])@h.norm['beta'])[0]
    v=cube.features(src,repair(rows.copy()),goal,[])
    now=(stamps[-1]-f.origin)/1.e9
    x=geometry(state[None].astype(float),m.sensor['constants'],(12.7,3.76,1.02,10.))
    g=geom(*measurement(state[None]),bands(src[-1:,1].copy()))
    w.buf.numpy()[0]=np.concatenate([sight(src),(v-h.norm['center'])/h.norm['scale'],[now],g.flatten(),(x@m.matrix[:x.shape[1]]).flatten()])
    w.aux.copy_(w.buf,non_blocking=True)
    f.features.copy_(w.aux[:,:1686]);m.context.geo.copy_(w.aux[:,1686:1751]);w.bias.copy_(w.aux[:,1751:])
    f.graph.replay();f.memory.copy_(f.outputs[0]);m.graph.replay();w.graph.replay()
    w.host.copy_(w.output,non_blocking=True)
    ready=torch.cuda.current_stream().record_event()
    # While the GPU finishes, prepare only exact optical observations.
    m.owner.vision.key=pixels[-1].copy()
    if not m.owner.model.mix.cursor.seen:
        m.owner.vision.value=proposal41.extract(pixels,sequences)[-1].copy()
    else:m.owner.vision.value=points(pixels[-1])
    ready.synchronize()
    buffer=w.host.numpy()[0]
    base,steady,pull=buffer[:24].reshape(3,8).astype(float)
    n=f.outputs[1].shape[1]
    code,stage,*logits=buffer[24:24+n].tolist()
    width=(5.,30.,55.)[int(code)]
    context=buffer[24+n:24+n+38][None]
    feature=w.host[:,24+n+38:].clone()
    m.owner.memo=(feature,f.features[:,1536:-1],torch.tensor([now],dtype=torch.float32),f.memory)
    handoff=not m.transferred and width==5.
    m.transferred=m.transferred or handoff
    r=pull if m.transferred else steady
    q=rows[-1,:6].astype(float)
    p,v=context[:,:5],context[:,5:35].reshape(1,5,6)
    step=r[:6]*m.units
    point=r[:6].tolist()+[float(base[6])]
    tr=dict(ready=True,task=u.task,chunk_stamp=stamps[-1],offset=0,advance=1,recomputed=True,solve_reason="single_step_joint_delta",
        component=int(r[7]),point=point,history=8,state_rows=rows.tolist(),missing_state_indices=miss,state_feedback_ns=query.get('state_feedback_ns'),
        policy_stage='MLR+IFA I2 '+f.name,incremental_epoch=15,m6_stage=int(stage),m5_weight=0.,jaw_source_mm=float(rows[-1,6]+u.units[6]*base[6]),
        jaw_logits=logits,jaw_goal_mm=width,arm_handoff=handoff,retain_epoch=15,jaw_parent_epoch=13,arm_model='steady',arm_step=1440,
        settle_model='Settle-Held',settle_weights=p[0].tolist(),settle_phase=PHASES[int(p.argmax())] if m.transferred else 'steady',
        settle_loss=float(context[0,35]),settle_recent=float(context[0,36]),settle_hold=float(context[0,37]))
    m.trace=f.trace=u.trace=tr
    if not m.transferred:return (q+step).tolist()+[width]
    prop=q+physical(q,step,m.meta)
    out=decision(p,v,q[None],prop[None],solve(jac(q[None])))[0]
    tr.update(arm_model='settle_held',arm_step=1560,sustain_proposal=prop.tolist(),arm_aligned_point=r[:6].tolist(),point=((out-q)/m.units).tolist()+point[6:])
    return out.tolist()+[width]
class Optical:
 key=None
 def __call__(self,pixels):
    if self.key is not None and np.array_equal(self.key,pixels):return self.value.copy()
    return points(pixels)
def make():
 optimize()
 m=Efficient(cfg)
 m.parent.owner=m
 m.vision=Optical()
 recovery.points=m.vision
 Prefix(m.parent)
 hp.SettleHeld=Prefix
 return m
