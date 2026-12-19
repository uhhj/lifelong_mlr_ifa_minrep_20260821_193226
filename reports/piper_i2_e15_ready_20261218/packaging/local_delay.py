"""Fixed E15 at the isolated release-to-push change, same-episode width-history delays."""
from feedback_motion import *
from ready_predictor import E15

def check_event(path):
    h=read(P/'handoff.json')
    def live_unchanged():return all(sha(s/k)==v for k,v in h['station'].items())
    assert live_unchanged()
    root=P/'deployment_candidate'
    assert all(sha(root/k)==v for k,v in h['files'].items())
    p=read(root/'profile.fragment.json')[h['profile']]
    event=read(P/'switch.json')
    assert event['unique_steps']==1 and event['signal']==sha(P/'signal.json')
    i=event['index'];t=event['pairs'][0]['index']
    key=read(D/'trials.json')['records'][i]
    assert sha(path)==key['capture_hash'] and sha(path.with_suffix('')/'inputs.jsonl')==key['input_hash']
    db=database(i,True,device='cpu')
    arm=array(db['arm'])
    assert digest(arm)==key['arm']
    model=E15(p)
    a,get=loadcase(path)
    tip=fk(arm)[0]
    move=np.linalg.norm(tip-fk(np.array([y['q'][:6]for y in a]))[0],axis=1)
    window=list(range(t-2,t+3))
    controls={}
    reports=[]
    for lag,bias in [(x,0.)for x in (0,1,2,3,4,5,6,8,10,12,15,18)]+[(0,b)for b in (-1.,-.25,.25,1.)]:
        result=[]
        for j in window:
            pix,q,stamps,seq=get(j,123)
            _,old,then,_=get(j-lag,123)
            rows=np.asarray(q['state_rows'],float)
            gap=np.asarray(old['state_rows'],float)[:,6]+bias
            assert rows.shape==(8,7) and len(gap)==8
            rows[:,6]=gap
            q=dict(q,state_rows=rows.tolist(),q=[*q['q'][:6],float(gap[-1])])
            y=model.predict_window(pix,q,stamps,seq)
            comp=int(model.trace['component'])
            if lag==bias==0:
                assert np.array_equal(y[:6],arm[j])
                controls[j]=comp
            pos=fk(np.asarray(y[:6]))[0]
            result.append((comp!=controls[j],float(np.linalg.norm(pos-tip[j])),float(gap[-1]),
                           (stamps[-1]-then[-1])/1.e6,float(pos[2]-tip[j,2])))
        r=result[2]
        reports.append(dict(lag_steps=lag,bias=bias,lag_ms=round(r[3],3),width_mm=round(r[2],3),
                         center_flip=r[0],flips=sum(x[0]for x in result),delta_z_mm=round(r[4],5),
                         delta_mm=[round(x[1],5)for x in result]))
    assert live_unchanged()
    out=dict(switch=sha(P/'switch.json'),source=sha(Path(__file__)),record=i,center=t,window_count=5,
             original_command_distance_quantiles=[50,95,99,100],original_command_distance_mm=stats(move),
             evidence=reports,hardware_commands=0)
    with (P/'local_delay.json').open('x')as f:f.write(json.dumps(out,separators=(',',':'))+'\n')
    print('PASS',sum(r['flips']for r in reports),flush=True)
if __name__=='__main__':check_event(Path(sys.argv[2]))
