"""Identical prior histories; exchange entire observed streams around the most recent approaches."""
from candidate import *
from archive_features import records
from staged_replay import archive
from ready_predictor import I2Ready
import runner,cv2
def changes(w,a):
    return [[int(i+a),int(w[i])]for i in np.flatnonzero(np.r_[True,np.diff(w)!=0])]
@torch.inference_mode()
def run():
    seed();cv2.setNumThreads(1);audit()
    m=I2Ready(runner.PROFILES['I2-MLR-IFA-E15-Sustain1560-A23-20261220'])
    head=final()
    src=read(D/'lock.json')['records']
    results=[]
    for i,a,n in [(0,90,107),(1,106,128)]:
        logged=list(records(src[i][0],n))
        yy=pos(arr(archive(i)['q'][:n,:6]))[:,1]
        m.reset_history()
        for args,h,w in logged[:a]:
            out=m.predict_window(*args)
            assert out[6]==h['p'][6] and np.array_equal(m.trace['jaw_logits'],w['plan']['jaw_logits'])
        original=m.memory.clone()
        assert original[0,0]==2 and original[0,1]==0
        for ref,l in [(2,120),(7,126)]:
            base=list(records(src[ref][0],l))
            y0=pos(arr(archive(ref)['q'][:l,:6]))[:,1]
            dist=abs(yy[:,None]-y0[None])
            index=dist.argmin(1)
            tests=[]
            for key in ['native','wrist','overhead','gap','joints','both_images','entire']:
                m.core.clear_frames()
                m.memory.copy_(original)
                state=original.clone()
                goals=[];after=[];confidence=[]
                for j,(args,h,w) in enumerate(logged[a:],a):
                    alt=base[index[j]][0];px=args[0].copy()
                    if key in ('wrist','both_images','entire'):px[:,1]=alt[0][:,1]
                    if key in ('overhead','both_images','entire'):px[:,0]=alt[0][:,0]
                    req=copy.deepcopy(args[1])
                    if key in ('gap','joints','entire'):
                        which={'gap':[6],'joints':list(range(6)),'entire':list(range(7))}[key]
                        for dim in ['q','state_rows']:
                            q=np.array(req[dim],float)
                            q[...,which]=np.array(alt[1][dim],float)[...,which]
                            req[dim]=q.tolist()
                    old=m.predict_window(px,req,*args[2:])
                    assert m.trace['ready'] and not m.trace['missing_state_indices']
                    if key=='native':assert old[6]==h['p'][6]
                    x,f,t,_=m._input()
                    with torch.jit.optimized_execution(False):
                        _,stage,raw=m.net(x,f,t,state)
                    dx=correction(head.step(x,f),state)
                    raw[:,0]+=dx
                    code=apply(raw.argmax(1),state[:,0],stage)
                    state=advance(state,code,t,x[:,-1]*1.e3)
                    after.append(int(WIDTH[int(code.item())]))
                    goals.append(old[6])
                    confidence.append(float(raw[0,0]-raw[0,1:].max()))
                tests.append(dict(swap=key,base=changes(np.array(goals),a),new=changes(np.array(after),a),
                    max_margin=round(max(confidence),4),closed=[int(sum(np.array(vals)==5))for vals in [goals,after]]))
            print(i,ref,[(r['swap'],r['closed'])for r in tests],flush=True)
            results.append(dict(i=i,ref=ref,span=[a,n],max_y_diff=float(dist[a:].min(1).max()),tests=tests))
    save('exchange.json',results)
    print('PASS')
if __name__=='__main__':run()
