"""Extra supervised rehearsal after handle release with the unmodified Steady teacher."""
from actuation_data import *
class Rehearsal(Actuation):
    def pools(self):
        parts=list(super().pools())
        a=self.base
        for src,n in [(0,33),(1,35)]:
            idx=np.flatnonzero((a.stage==LATE)&a.nat&(a.src==src))
            parts.append((idx,n,'preserve later '+str(src)))
        parts.append((np.flatnonzero(self.paircode==22),20,'cube transition'))
        parts.append((np.flatnonzero((self.t==APP)&self.clean),12,'preserve native approach'))
        return parts
    def preserve(self,h):
        super().preserve(h)
        parent=copy.deepcopy(h)
        parent.load_state_dict(candidate('actuation')['model'])
        with torch.no_grad():
            m,_,l=rawhead(parent,self.z)
            self.recent=modal(m,l)[:,:6]*self.u
    @torch.no_grad()
    def later(self,h):
        idx=np.flatnonzero((self.t==LATE)&(self.clean|(self.paircode==22)))
        m,_,l=rawhead(h,self.z[gpu(idx)])
        v=numpy(modal(m,l)[:,:6]*self.u)
        deg=abs(np.degrees(v-numpy(self.anchor)[idx]))
        change=norm(estimates(self.q[idx],v)-self.base_delta[idx])
        return dict(n=len(idx),degrees=avg(deg),worst_axis=avg(deg.max(1)),p90=rnd(np.percentile(deg.max(1),90),6),
              mean=avg(change),j4=avg(deg[:,3]),j4_p95=rnd(np.percentile(deg[:,3],95),6))
