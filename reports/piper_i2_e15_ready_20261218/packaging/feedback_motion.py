"""Closed gripper-signal sensitivity through the full raw-image predictor, with recorded arm and scene.
Run from packaging with the console source directory and eight archived file paths. No device I/O.
"""
from pathlib import Path
import sys,json,hashlib
P=Path(__file__).resolve().parent
D=P.parent
sys.path.insert(0,str(D))
from response import Curves,Response,outcome,database,array,archived
from mock_run import s,sha,read,loadcase,runner,split_goal,cv2,I2Ready,np,torch
from i1_eef_ik import fk

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def stats(v):
    return [round(float(t),7) for t in np.percentile(v,[50,95,99,100])]

def summary(t):
    return dict(n=len(t),tip_mm=stats(t[:,0]),max_joint_deg=stats(t[:,1]),
                component_changed=int(t[:,2].sum()),over_1mm=int((t[:,0]>1).sum()),
                over_2mm=int((t[:,0]>2).sum()),goal_changed=int(t[:,3].sum()),
                y_matches=int(t[:,4].sum()),push=int(t[:,5].sum()))

def run(paths):
    assert __debug__ and len(paths)==8
    cv2.setNumThreads(1)
    draft=read(P/'handoff.json')
    proof=read(P/'menu.json')
    check=lambda:all(sha(s/k)==v for k,v in {**draft['station'],**proof['console_sources']}.items())
    assert check() and draft['profile'] not in runner.PROFILES
    root=P/'deployment_candidate'
    assert all(sha(root/k)==v for k,v in draft['files'].items())
    assert sha(root/'ready_predictor.py')==sha(D/'ready_predictor.py')
    p=read(root/'profile.fragment.json')[draft['profile']]
    assert hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()==proof['candidate_profile']
    model=I2Ready(p)
    reference=read(D/'endtoend_A23.json')['measurements']
    meta=read(D.parent/'i2_e15_A4_20261218'/'field_index.json')['logs']
    base=read(D/'response.json')['items']
    tables={i:Curves(database(i,True,device='cpu')) for i in range(3,8)}
    prior=read(D.parent/'i2_e15_diagnosis_20261218'/'interventions.json')
    reports=[]
    aggregate=[]
    stages=[[] for _ in range(6)]
    for i,path in enumerate(paths):
        if i<3:continue
        assert sha(path)==meta[i]['log'] and sha(path.with_suffix('')/'inputs.jsonl')==meta[i]['inputs']
        a,get=loadcase(path)
        db=database(i,True,device='cpu')
        cmd=array(db['cmd'])
        e=archived.boundaries(cmd)
        ts=array(db['times']).astype(float)
        arm=array(db['arm'])
        assert digest(arm)==reference[i]['arm_hash']
        tip=fk(arm)[0]
        q=fk(np.array([r['q'][:6]for r in a]))[0]
        span=prior[i]['motion']
        start,end=span['push_start'],span['push_end']
        idx=np.arange(start,min(end,len(q)-6))
        push=np.zeros(len(q),bool)
        push[idx[(q[idx+6,1]-q[idx,1])>4.]]=True
        assert int(push.sum())==read(D/'arm_diagnostic.json')['items'][i-3]['n']
        for donor in [None]+[v for v in tables if v!=i]:
            model.reset_history()
            sim=Response(tables[donor])if donor!=None else None
            arm_out=[];goals=[];components=[];routed=[];last=None
            for j in range(len(a)):
                pix,query,times,seq=get(j,100*i+(donor or 0))
                tt=(np.array(times,dtype=np.int64)-a[0]['stamp'])/1.e9
                if sim:
                    widths=sim.evaluate(tt)
                    rows=np.array(query['state_rows'],dtype=float)
                    assert rows.shape==(8,7)
                    rows[:,6]=widths
                    query=dict(query,state_rows=rows.tolist(),q=[*query['q'][:6],float(widths[-1])])
                out=model.predict_window(pix,query,times,seq)
                assert model.trace['ready']and model.trace['history']==8 and np.isfinite(out).all()
                want=runner.pika_binary_goal(p,out[6],query['q'][6])
                last=split_goal(want,last,model.trace['m6_stage'],30)
                if sim:sim.observe(j,tt[-1],widths[-1],int(last))
                goals.append(out[6]);routed.append(last)
                components.append(int(model.trace['component']))
                arm_out.append(out[:6])
            assert np.array_equal(routed,goals)
            z=np.array(arm_out);g=np.array(routed,dtype='<i8');ids=np.array(components)
            if not sim:
                assert digest(z)==reference[i]['arm_hash'] and digest(g)==reference[i]['intents']
                ref_ids=ids
                ref_goal=g
                print('control',i,len(z),'bitwise equal',flush=True)
                continue
            rep=outcome(g,cmd,ts)
            motion=fk(z)[0]
            a1=np.linalg.norm(motion-tip,axis=1)
            a2=np.rad2deg(abs(z-arm)).max(1)
            ys=(motion[:,1]>q[:,1])&push
            table=np.stack([a1,a2,ids!=ref_ids,g!=ref_goal,ys,push],axis=1)
            aggregate.append(table)
            segment=np.searchsorted(e[:5],np.arange(len(g)),side='right')
            for k,v in enumerate(stages):v.append(table[segment==k])
            r=summary(table)
            earlier=next(v for v in base[i-3]['cross'] if v['donor']==donor)
            confirm=(r['goal_changed']==earlier['changed'] and
                     rep=={k:v for k,v in earlier.items() if k not in ('donor','changed')})
            reports.append(dict(i=i,donor=donor,metrics=r,cycles=rep['both'],push_goal=rep['press']['stable'],
                                changes=rep['changes'],prior_summary_equal=confirm))
            print('pair',i,donor,'error mm',r['tip_mm'],'axes',r['max_joint_deg'],'summary',confirm,flush=True)
    assert len(reports)==20 and check()
    result=dict(source=sha(Path(__file__)),previous=sha(D/'response.json'),
           end_to_end=sha(D/'endtoend_A23.json'),profile=proof['candidate_profile'],
           manifest=sha(P/'handoff.json'),control_equal=5,hardware_commands=0,
           metrics=summary(np.vstack(aggregate)),quantiles=[50,95,99,100],
           stages=[summary(np.vstack(v))for v in stages],trials=reports)
    with (P/'signal.json').open('x')as f:f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    print('done',result['metrics'],flush=True)
if __name__=='__main__':run(list(map(Path,sys.argv[2:])))
