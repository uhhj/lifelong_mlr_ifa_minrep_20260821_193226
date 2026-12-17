"""Reduce the local replay to reviewed aggregate metrics and file identities."""
from inputs import *
from alignment import anchor,estimate
from baseline import check
import hashlib
def evidence():
    frozen=rd(root/'baseline.json')
    check_now=check()
    assert all(frozen[k]==v for k,v in check_now.items())
    r=rd(root/'continuous.json')
    p=rd(root/'preview.json')
    a=rd(root/'compare.json')
    results=[]
    refs=anchor()
    controls={}
    for split in ['val','test']:
        records=[m for m in marks if m['split']==split]
        assert len(records)==8 and not set(m['rank'] for m in records).intersection(m['rank'] for m in train)
        from correction import Correction
        bank=dict(np.load(root/'bank.npz'))
        weights=[]
        for m in records:
            i=m['start']
            weights.append(round(float(Correction(bank,state[i],images[i:i+8]).bias),5))
        controls[split]=weights
    for k,(s0,s1,prev,log) in enumerate(zip(r,a,p,frozen['runs']),1):
        comp={}
        for name,result in s0.items():
            comp[name]={n:result[n]for n in ('dy','n','max_delta','max_speed','max_gap_deg','grip_diff','transition','mix')}
            comp[name]['close']=[dict(index=h['close'],ref=h['samples'][0]['to_train_deg'],
                historical=h['samples'][0]['to_first_deg'],projection=h['samples'][0]['projected_norm'],
                ref_near16=h['samples'][-1]['to_train_deg'],projection_near16=h['samples'][-1]['projected_norm'])
                for h in result['handle']]
        events=s0['M5']['events']
        assert [e for e in events if e[2]=='edge']==s0['M4']['events']
        assert not s1['methods']['M5']['flags']
        missed=[]
        # A historical window past the simulated refresh is censored for device response.
        z=dict(np.load(root/f'run{k}.npz'))
        for ix,ts,op,goal,w,c,digest in events:
            if op!='refresh':continue
            edge=max(j for j in log['writes'] if j<ix)
            stamps=z['stamp'][edge:ix+1]
            missed.append(dict(edge=edge,i=ix,wait=round(float(z['t'][ix]-z['t'][edge]),4),
                width=stat(z['q'][edge:ix+1,6]),median_mA=field(np.median(z['current'][edge:ix+1])),
                distinct=len(np.unique(stamps)),status=np.unique(z['status'][edge:ix+1]).tolist(),
                original_tail=stat(z['q'][ix:,6]),candidate_device_response=None))
        results.append(dict(original=log,methods=comp,events=events,probe=missed,stationary=prev['stationary'],
            paired_shift=prev['last'],training_shift=s0['M5']['initial'],
            chunk_replay=[s1['methods']['M5']['n'],s1['methods']['M5']['first']['dy']]))
    return dict(profile=key,duration=23,jaw=[5,55],opcode='0x17',weights=frozen['weights'],
        unchanged=sorted(frozen['sources'].keys())==sorted(check_now['sources'].keys()) and frozen['sources']==check_now['sources'],
        source_count=len(frozen['sources']),station={n:frozen['sources'][n]for n in
        ['runner.py','i2_release_m4.py','profiles.json','pika_usb17.py','bus.py']},
        analysis={n.name:hashlib.sha256(n.read_bytes()).hexdigest()for n in root.glob('*.py')},
        split=[len(train),len(controls['val']),len(controls['test'])],validation=rd(root/'jacobian.json')[1:],
        reference_mix=controls,runs=results)
if __name__=='__main__':
    info=evidence()
    dump('evidence.json',info)
    print(json.dumps(info))
