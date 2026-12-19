"""Compile the gripper head into a single inference module. No calls to hardware."""
from optimize import *
class JawStep(nn.Module):
    def __init__(self,teacher,head):
        super().__init__()
        self.teacher=teacher
        self.head=head
    def forward(self,x,stage,t,state):
        xx=compact(self.teacher,x)
        w=observations(xx)
        z=self.head.encode(xx,w)
        p=self.head.phase(stage,state)
        c=self.head.context(state,t,w,p)
        logits=self.head.logits(z,state[:,0],c)
        route=p.argmax(-1)
        target=old.apply(logits.argmax(-1),state[:,0],route)
        updated=advance(state,target,t,w[:,0])
        return updated,route,logits
def export_step(s,name):
    src.ch.setup();audit(s)
    ctx=init_stage(s)
    policy=JawStep(a4.reload(ctx),model(ctx,name)).eval().requires_grad_(False)
    db=database(3,True)
    sample=(db['x'][0,0:1],db['stage'][0,0:1],db['times'][0:1],old.blank(1))
    tr=torch.jit.freeze(torch.jit.trace(policy,sample,check_trace=True).eval())
    out=ROOT/('step_'+name+'.pt')
    tr.save(str(out))
    frozen=torch.jit.load(str(out),map_location='cuda').eval()
    del tr
    check=np.load(ROOT/('private_'+name+'.npz'))
    assert sha(ROOT/('private_'+name+'.npz'))==read(ROOT/('regression_'+name+'.json'))['paths']
    meta=dict(name=name,code=sha(Path(__file__)),base=PIN,parent=A4HASH,head=sha(ROOT/(name+'.pt')),
              step=sha(out),bytes=out.stat().st_size,logs=[])
    for i in range(8):
        db=database(i,True)
        n=len(db['times'])
        with torch.no_grad():
            xx=convert(policy.teacher,db)
            z,state,gg,st=field.decode_main(Runner(policy.head),xx,False)
            assert np.array_equal(gg,check['causal'+str(i)])
            prior=state[0,:-1]
            raw=(db['x'][0],db['stage'][0],db['times'],prior)
            direct=policy(*raw)
            compiled=frozen(*raw)
            err=float((direct[2]-compiled[2]).abs().max())
            assert torch.equal(direct[0],compiled[0]) and torch.equal(compiled[0],state[0,1:])
            assert np.array_equal(array(compiled[1]),st)
            meta['logs'].append(dict(i=i,n=n,max_logit_error=err,command_disagreements=0,route_disagreements=0))
    save('compiled_'+name,meta)
    audit(s)
    print('done',name,flush=True)
if __name__=='__main__':export_step(Path(sys.argv[1]),sys.argv[2])
