"""Sensitivity probe. Change aperture before *all* networks while keeping the recorded RGB and joints."""
from stream4 import *
from field_cache import scan_record,SettleHeld
def run(i,parent,stream,case,stop=445):
    b=rawdata(i);sent=array(b['recorded']);obs=array(b['q'])
    stamp=array(b['stamp']);trigger=360 if i==5 else 455
    assert sent[trigger,6]==30.
    start=stamp[trigger]
    target=None
    before=[];after=[];count=0;scores=[];new=[];raw=[]
    parent.reset_history();stream.reset()
    for j,(_,args,msg,_)in enumerate(scan_record(i)):
        images,req,ts,seq=args
        if j>trigger and case!='actual':
            for hist,tm in zip(req['state_rows'],ts):
                if tm<=start:continue
                if target is None or tm<=target:val=55.
                else:
                    # Replay the demonstration of the same servo response offset in time.
                    s=start+(tm-target)
                    val=float(np.interp(s-start,stamp[:j+1]-start,obs[:j+1,6]))
                hist[6]=val
            req['q']=req['q'][:6]+[req['state_rows'][-1][6]]
        proposal=parent.predict_window(images,req,ts,seq)
        m=parent.trace
        assert m['ready']and not m['missing_state_indices']
        axes,code,stage,f=stream.from_prefix(parent,images,proposal)
        before.append(int(proposal[6]));after.append(int(MM[code]))
        scores.append(float(f[13])if f is not None else -999.)
        new.append(axes);raw.append(float(req['q'][6]))
        if j<=trigger:
            assert np.allclose(proposal[:6],array(b['axes'][j]),atol=1.e-9,rtol=0)
            assert proposal[6]==MM[int(b['code'][j])]
            count+=1
        if j>=trigger and target is None and code==1:target=ts[-1]
        if j>=stop:break
    def events(a):return [[int(k),int(a[k])]for k in [0,*changes(np.array(a))]]
    def first(a):
        take=np.flatnonzero(np.array(a)==30)
        return int(take[0])if len(take)else None
    close=first(after)
    y=pose(new)-pose(obs[:len(new),:6])
    result=dict(i=i+1,case=case,rows=len(after),original_input_matched=count,parent=events(before),picked=events(after),decision=close,
        old_close=first(before),first_width=(raw[close]if close is not None else None),delay=(int(stamp[close]-start)/1.e9 if close is not None else None),
        top_score=float(np.max(scores[trigger:stop+1])),empty_again=int(sum(v==55 for v in after[close:]))if close is not None else None,
        mean_z_first10=float(y[close:close+10,2].mean())if close is not None else None,
        lift=int((y[375:401,2]>0).sum()))
    return result
@torch.inference_mode()
def main():
    os.nice(8)
    seed(596);torch.set_num_threads(1)
    assert audit()['station_digest']==readj('audit')['station_digest']
    parent=SettleHeld(profile)
    stream=readout()
    with torch.jit.optimized_execution(False):
        results=[]
        for name in ['actual','delay_after_own_close']:
            r=run(5,parent,stream,name)
            log(name,r);results.append(r)
    save('feedback',dict(episodes=results,peak_mib=torch.cuda.max_memory_reserved()/2**20,
        controls=0,held_fixed=['both recorded RGB streams','joint feedback','sampling times']))
    log('PASS')
if __name__=='__main__':main()
