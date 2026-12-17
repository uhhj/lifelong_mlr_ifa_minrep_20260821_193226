"""Recompute the M6 prefix and the recorded M6 output at every dispatch."""
from policy import *
import runner
from i2_m6_motion import split_goal,coordinated
from i2_m5_motion import blend_target
from i1_native_can import bounded_i1_target

def native(row,q,prev,meas,dt,w):
    out=bounded_i1_target(row,meas,prev,dt,b3_tracking=True,arm_only=True)
    return coordinated(prev,blend_target(row,prev,out,w),q,row,w)
@torch.inference_mode()
def main():
    model=runner.load_policy(runner.PROFILES[N])
    results=[]
    for k,f in enumerate(F,1):
        z=dict(np.load(D/f'field_{k}.npz'))
        r,st,a,h=get(f)
        model.reset_history()
        prev=st['initial'];stamp=None;last=None;cache1={}
        err=[];cmd=[];diff=[];inputs=[];fl=[]
        for j,(v,row) in enumerate(zip(a,h)):
            win=row['window'];stamps=[w['stamp'] for w in win]
            seq=[tuple(w['cameras'][cam]['sequence'] for cam in ('external','wrist'))for w in win]
            for w in win:
                if w['stamp']not in cache1:cache1[w['stamp']]=rgb(f,dict(window=[w]))[0]
            pixels=np.stack([cache1[w['stamp']] for w in win])
            query=dict(q=row['q'],state_rows=row['plan']['state_rows'],mode_at_query='execute',execution=1,previous_sent=prev,previous_stamp=stamp)
            out=model.predict_window(pixels.transpose(0,1,3,4,2),query,stamps,seq)
            if model.trace['recomputed']:
                inputs.append(pixels)
                fl.append(model.trace['solve_reason']=='window_changed')
            assert model.trace['offset']==z['offset'][j]
            err.append(np.max(abs(z['raw'][j]-out)))
            last=split_goal(out[6],last,model.trace['m6_stage'],30)
            diff.append(int(z['sent'][j,6]!=last))
            prev=native(out,z['q'][j],prev,z['meas'][j],z['dt'][j],model.trace['m5_weight'])+[last]
            cmd.append(np.max(abs(z['sent'][j]-prev)))
            stamp=stamps[-1]
        print(k,len(a),max(err),max(cmd),sum(diff),flush=True)
        assert max(err)<1.e-5 and max(cmd)<1.e-5 and not sum(diff)
        np.savez(D/f'frames{k}.npz',images=np.array(inputs),reset=fl)
        results.append(dict(n=len(a),raw=max(err),command=max(cmd),jaw=sum(diff)))
        put('baseline.json',results)
if __name__=='__main__':main()
