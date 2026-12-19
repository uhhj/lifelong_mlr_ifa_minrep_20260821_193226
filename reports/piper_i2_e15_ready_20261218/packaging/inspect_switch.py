"""Reconcile the observed single-step component changes with their immediate neighbors."""
from feedback_motion import *
from ready_predictor import E15

def locate(path):
    manifest=read(P/'handoff.json')
    assert all(sha(s/k)==v for k,v in manifest['station'].items())
    root=P/'deployment_candidate'
    assert all(sha(root/k)==v for k,v in manifest['files'].items())
    profile=read(root/'profile.fragment.json')[manifest['profile']]
    index=3
    key=read(D/'trials.json')['records'][index]
    assert sha(path)==key['capture_hash'] and sha(path.with_suffix('')/'inputs.jsonl')==key['input_hash']
    a,get=loadcase(path)
    db=database(index,True,device='cpu')
    arm=array(db['arm'])
    assert digest(arm)==key['arm']
    reference=fk(arm)[0]
    cmd=array(db['cmd'])
    edges=archived.boundaries(cmd)
    at=(np.array([r['stamp'] for r in a],dtype=np.int64)-a[0]['stamp'])/1.e9
    prior=read(P/'signal.json')
    reports=read(D/'response.json')['items'][0]['cross']
    drivers={};events={}
    for case in reports:
        donor=case['donor']
        curve=Curves(database(donor,True,device='cpu'))
        sim=Response(curve)
        assert case['changes']==5 and case['both'] and case['press']['stable']
        r,b=case['parts']
        delays=[r['contact'],r['release'],b['contact'],b['release'],case['press']['offset']]
        indices=[int(i+z) for i,z in zip(edges[:5],delays)]
        for j,k in zip(indices,(5,55,30,55,5)):
            width=sim.evaluate(at[j:j+1])[0]
            sim.observe(j,at[j],width,k)
        drivers[donor]=sim
        events[donor]=indices
    model=E15(profile)
    start,stop=map(int,edges[3:5])
    obs=fk(np.array([y['q'][:6] for y in a]))[0]
    groups={i:[]for i in drivers}
    checks=0
    for j in range(start-1,stop+1):
        pix,query,times,seq=get(j,1)
        y=model.predict_window(pix,query,times,seq)
        assert np.array_equal(y[:6],arm[j])
        k=int(model.trace['component'])
        checks+=1
        tt=(np.array(times,dtype=np.int64)-a[0]['stamp'])/1.e9
        for donor,sim in drivers.items():
            alt=sim.evaluate(tt)
            rows=np.array(query['state_rows'],dtype=float)
            raw=float(rows[-1,6])
            rows[:,6]=alt
            altered=dict(query,state_rows=rows.tolist(),q=[*query['q'][:6],float(alt[-1])])
            pred=model.predict_window(pix,altered,times,seq)
            z=fk(np.asarray(pred[:6]))[0]
            delta=z-reference[j]
            changed=int(model.trace['component'])
            groups[donor].append(dict(i=j,branch=[k,changed],gaps_mm=[round(raw,4),round(float(alt[-1]),4)],
                         diff_mm=round(float(np.linalg.norm(delta)),7),delta_xyz_mm=delta.round(4).tolist(),
                         step_mm=[round(float(np.linalg.norm(q-obs[j])),4)for q in (reference[j],z)]))
    rows=[]
    for donor,items in groups.items():
        run=next(q for q in prior['trials'] if q['i']==index and q['donor']==donor)
        flips=[i for i,x in enumerate(items) if x['branch'][0]!=x['branch'][1]]
        assert len(flips)==run['metrics']['component_changed']
        for t in flips:
            assert 0<t<len(items)-1
            x=items[t];j=x['i']
            assert abs(x['diff_mm']-run['metrics']['tip_mm'][-1])<1.e-5
            rows.append(dict(donor=donor,index=j,after_release_ms=round(float(1000*(at[j]-at[events[donor][3]])),2),
                      to_push_ms=round(float(1000*(at[events[donor][4]]-at[j])),2),
                      reference_offset=j-start,branch=x['branch'],delta_xyz_mm=x['delta_xyz_mm'],step_mm=x['step_mm'],
                      gap_mm=x['gaps_mm'],adjacent_mm=[q['diff_mm'] for q in items[t-1:t+2]]))
    report=dict(source=sha(Path(__file__)),signal=sha(P/'signal.json'),index=index,hardware_commands=0,
                controls=checks,unique_steps=len(set(r['index'] for r in rows)),pairs=rows)
    assert all(sha(s/k)==v for k,v in manifest['station'].items())
    with (P/'switch.json').open('x') as f:f.write(json.dumps(report,separators=(',',':'))+'\n')
    print('PASS',report,flush=True)
if __name__=='__main__':locate(Path(sys.argv[2]))
