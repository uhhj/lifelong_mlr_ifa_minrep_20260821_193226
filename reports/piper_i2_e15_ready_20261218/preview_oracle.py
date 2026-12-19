"""Produce a server-local regression oracle for the actual console preview pipeline."""
from check_fixed import *
@torch.inference_mode()
def reference(s):
    src.ch.setup();audit(s);check()
    name=read(ROOT/'push_selection.json')['name']
    ctx=init_stage(s)
    data,d=split('val')
    r=Runner(model(ctx,name));ev=DemoEval(data,d)
    assert ev.run(r,record=True)==read(ROOT/'confirm_val.json')['results'][name]['causal']
    ix,lens,_,_=gather_plan(d)
    ix=torch.as_tensor(ix,device='cuda')
    x=data['x'][0,ix];w=observations(x)
    st,ph=r.decode(encode_seq(r.m,x,w),w,data['stage'][0,ix],data['times'][ix])
    g=np.concatenate([MM[a[:n].astype(int)]for a,n in zip(array(st[:,1:,0]),lens)]).astype('<i8')
    assert len(g)==3408 and set(g)=={5,30,55}
    save('preview_oracle',dict(name=name,n=len(g),intent=digest(g),script=sha(Path(__file__)),
        selected=sha(ROOT/'push_selection.json'),index=digest(d['idx'])))
    print('done')
if __name__=='__main__':reference(Path(sys.argv[1]))
