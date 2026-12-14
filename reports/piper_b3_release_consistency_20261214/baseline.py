from core import *
import torch

@torch.inference_mode()
def main(station):
    setup(station)
    from wrist_approach.predictor import WristApproach
    p=profile(station)
    torch.set_num_threads(2)
    model=WristApproach(p)
    assert model.graph and model.post.graph
    out=[]
    for n,f in enumerate(select(station),1):
        model.reset_history()
        errors=[];goals=[];flags=[]
        for j,x,row,args in archive(f):
            pred=model.predict_window(*args)
            t=model.trace
            errors.append(float(np.max(abs(np.array(x['p'])-pred))))
            flags.append(all(t[k]==x['plan'][k] for k in ('jaw_intent','offset','recomputed','policy_stage')))
            goals.append(pred[-1])
            assert row['pika_target_mm']==pred[-1] and flags[-1]
        out.append(dict(run=n,n=len(goals),max_error=max(errors),commands=events(goals)))
        print(n,len(goals),max(errors),len(events(goals)))
    save(ROOT/'baseline.json',out)

if __name__=='__main__':main(Path(sys.argv[1]))
