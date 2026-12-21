"""I2 Steady -> Settle-Held -> Sustain. Inference only, using the frozen Retain readout."""
import numpy as np
import torch
from catalog import WORK, digest
from retain_predictor import Retain
from i1_eef_ik import fk
from b3_state5_policy import align_states

ORIGINAL = 2
PHASES = ('seating','onset','sustain','retry','return')

# Keep the training-time observation, coordinate conversion and blend exactly.
def bands(view):
    # Centroid, support and spread at several heights. Keep ambiguous data.
    g=view.astype('f').mean(1)
    a=[]
    axis=np.arange(55,146,dtype='f')-106.35
    for lo,hi in [(84,91),(91,97),(97,102),(102,106)]:
        p=g[:,lo:hi,55:146]
        w=(1./(1.+np.exp((p-53.)/6.))).mean(1)
        mid=(axis*w).sum(1)/(w.sum(1)+.02)
        sd=np.sqrt((((axis-mid[:,None])**2)*w).sum(1)/(w.sum(1)+.02))
        a.extend([mid,w.sum(1),sd])
    return np.stack(a,1)

def jac(q):
    q=np.asarray(q,dtype='d')
    x,r=fk(q)
    xx,rr=fk(q[:,None]+np.eye(6)[None]*1.e-5)
    dr=np.swapaxes(r,-1,-2)[:,None]@rr
    rv=.5*(dr-dr.transpose(0,1,3,2))[:,:,[2,0,1],[1,2,0]]
    return np.concatenate((xx-x[:,None],rv*100),-1).transpose(0,2,1)/1.e-5
def solve(j):
    # Damped local six-dimensional coordinate conversion, no projection on a command envelope.
    tr=j.transpose(0,2,1)
    return np.linalg.solve(tr@j+np.eye(6)*100,tr)

def measurement(hist):
    q=hist[:,[0,3,5,6,7],:6].astype('d')
    p,R=fk(q)
    rot=R[:,-1]
    motion=p[:,-1:]-p[:,[0,2,3]]
    return p[:,-1],rot,motion,hist[:,:,6].astype(float)*1000.
def geom(p,rot,motion,w,view):
    # Scaling affects learning only. No widths, velocities or targets are clipped here.
    shift=(p-[210,207,24])/[22,26,17]
    att=np.c_[rot[:,:,0],rot[:,:,2]]-[-.96,0,0,.12,.78,-.58]
    speed=motion/np.array([[15,22,12],[6,8,5],[4,5,3]])
    im=view.reshape(-1,4,3)
    vc=(im-[0,15,8])/[11,12,8]
    d=w[:,[-1]]-w[:,[0,3,5,6]]
    u=w[:,[0,4,6,7]]
    rbf=np.exp(-.5*((u[:,:,None]-[4.,11.,18.,35.,55.])/[3,4.5,5.,8.,9.])**2)
    cadence=np.c_[(w-24)/26.,d/[35.,22.,15.,10.],rbf.reshape(len(p),-1)]
    return np.c_[shift,np.tanh(shift),att*3.5,speed.reshape(len(p),-1),vc.reshape(len(p),-1),cadence].astype('f')

def decision(prob,delta,q,su,Jinv):
    # Mixture of local contact proposals and the original arm policy.
    v=np.einsum('ij,ijk->ik',prob,delta)-prob[:,ORIGINAL,None]*delta[:,ORIGINAL]
    return q+np.einsum('ijk,ik->ij',Jinv,v)+prob[:,ORIGINAL,None]*(su-q)


def scripted(entry):
    path = WORK / entry['path']
    if digest(path) != entry['sha256']:
        raise ValueError('I2 权重摘要不一致 ' + entry['model'])
    return torch.jit.load(str(path), map_location='cuda').eval()


class ConditionedJaw(torch.nn.Module):
    """Commit the causal history once per full observation, just like the training export."""
    def __init__(self, profile, residual):
        super().__init__()
        self.transition = scripted(profile['settle_transition'])
        self.held = scripted(profile['settle_held'])
        self.residual = residual
        self.register_buffer('geo', torch.zeros((1,65), device='cuda'))
        self.register_buffer('flags', torch.zeros((1,3), device='cuda'))
        self.register_buffer('latest', torch.zeros((1,38), device='cuda'))

    def forward(self, x, stage, t, state):
        p, v, w, recent, hold, next_mem = self.transition(x, stage, t, state, self.flags, self.geo)
        route, raw = self.held(x, stage, t, state, w, recent, hold)
        st, mode, out = self.residual(x, stage, t, state, route, raw)
        marks = torch.maximum(self.flags[:,:2], torch.stack([(st[:,0]==0).float(), (st[:,0]==1).float()],1))
        self.flags.copy_(torch.cat([marks, next_mem[:,None]],1))
        self.latest.copy_(torch.cat([p, v.flatten(1), w[:,None], recent[:,None], hold[:,None]],1))
        return st, mode, out


class SettleHeld(Retain):
    @torch.inference_mode()
    def __init__(self, profile):
        super().__init__(profile)
        self.context = ConditionedJaw(profile, self.first.net.residual).eval()
        self.first.net = self.context
        self.first._capture()
        self.reset_history()

    @torch.inference_mode()
    def reset_history(self):
        super().reset_history()
        if hasattr(self, 'context'):
            self.context.flags.zero_()
            self.context.latest.zero_()

    @torch.inference_mode()
    def predict_window(self, pixels, query, stamps, sequences):
        if self.first.session != query['execution']:
            self.context.flags.zero_()
            self.context.latest.zero_()
        if len(stamps) == 8:
            rows, _ = align_states(stamps, query['state_rows'])
            h = rows[None].copy()
            h[:,:,6] *= .001
            wrist = pixels[-1:,1].transpose(0,3,1,2).copy()
            g = geom(*measurement(h), bands(wrist))
            self.context.geo.copy_(torch.from_numpy(g))
        # The inherited predictor gives Steady before the first handle close,
        # and the unchanged Sustain proposal thereafter, on the same input.
        target = super().predict_window(pixels, query, stamps, sequences)
        tr = self.trace
        if not tr['ready']:
            return target
        data = self.context.latest.cpu().numpy()
        p, v = data[:,:5], data[:,5:35].reshape(1,5,6)
        tr.update(settle_model='Settle-Held', settle_weights=p[0].tolist(),
                  settle_phase=PHASES[int(p.argmax())] if self.transferred else 'steady',
                  settle_loss=float(data[0,35]), settle_recent=float(data[0,36]),
                  settle_hold=float(data[0,37]))
        if not self.transferred:
            return target
        q = np.asarray(tr['state_rows'][-1], np.float32)[None,:6].astype(float)
        proposed = np.asarray(target[:6], float)[None]
        # Phase names are diagnostic only. All learned weights are used continuously.
        out = decision(p, v, q, proposed, solve(jac(q)))[0]
        tr.update(arm_model='settle_held', sustain_proposal=target[:6],
                  point=((out-q[0])/self.units).tolist()+tr['point'][6:])
        return out.tolist()+[target[6]]
