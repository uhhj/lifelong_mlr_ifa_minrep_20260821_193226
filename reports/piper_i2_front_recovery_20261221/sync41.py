"""Keep the approach history in the same action alphabet as the final model response.
A parent's counterfactual close must not be committed as a real previous close.
"""
from branch41 import *
from datetime import datetime,timezone
class Synced(Branch):
    @torch.inference_mode()
    def forward(self,pixels,query,stamps,sequences):
        f=self.core.first
        fresh=f.session!=query['execution']
        if fresh:self.reset()
        before=not self.mix.cursor.seen
        if before:
            old=f.memory[:,:4].clone()
            marks=self.core.context.flags[:,:2].clone()
            prior_transfer=self.core.transferred
        p,m=super().forward(pixels,query,stamps,sequences)
        if m is None:return p,m
        # This affects history only, never the target, gripper width or the decision to send.
        changed=before and m['mix']>0 and p[6]!=m['hand']
        if changed:
            # The frozen Retain step has advanced the history once. Replace its last
            # command bit and retain the open-state origin. Keep all measured features.
            f.memory[0,:4].copy_(old[0])
            f.memory[0,-1]=0.
            self.core.context.flags[:,:2].copy_(marks)
            self.core.transferred=prior_transfer
            self.core.router.reset()
            self.core.pick4.c.reset()
            self.place.last=p[6]
        m['reconciled']=bool(changed)
        m['approach']=not self.mix.cursor.seen
        m['parent_transfer']=self.core.transferred
        return p,m
def package():
    a=get('branch_manifest');spec=signature()
    assert all(a[k]==v for k,v in spec.items())
    files={**spec['files'],**{k:sha(D/k)for k in ['sync41.py','syncpass41.py']}}
    sig=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    return dict(parent=a['private_bundle'],files=files,private_bundle=sig,config=spec['config'],settings=get('audit')['settings'],
      core=get('audit')['artifacts'],architecture='frozen MLR+IFA I2 E15 and Quiet 2100, action-conditioned front readout, consistent pre-close history',
      release_anchor='independent frozen cal1 estimator on actual observations',scope='offline-only',training=50,validation=8,test=8)
if __name__=='__main__':
    assert not(D/'sync_manifest.json').exists()
    spec=package()
    save('sync_manifest',dict(**spec,utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds')))
    emit('SEALED',spec['private_bundle'])
