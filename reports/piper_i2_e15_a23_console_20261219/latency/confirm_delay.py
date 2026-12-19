"""Evaluate which full camera windows already existed while the preceding prediction was in flight."""
from stage_latency import *
import json


def rows(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]


def analyze(station,path):
    sys.path.insert(0,str(station))
    from i1_schedule import latest_window,stamp_of
    assert digest(station/'i1_schedule.py')==expected()['i1_schedule.py']
    logs=rows(path)
    assert logs[0]['task']==ID and logs[-1]['outcome']=='preview'
    folder=path.with_suffix('')
    inputs=rows(folder/'inputs.jsonl')
    received={v['stamp']:v['mono_ns'] for v in logs if v['event']=='prediction'}
    roles=('external','wrist')
    camera={k:folder/('camera_timing_'+k+'.jsonl') for k in roles}
    frames=[[x for x in rows(camera[k]) if x.get('kind')=='frame'] for k in roles]
    result=[]
    ms=lambda t:round(t/1e6,4)
    for t in [v['mono_ns'] for v in logs if v['event']=='start_confirmed']:
        i=next(i for i,r in enumerate(inputs)if r['stamp']>=t)
        previous,chosen=inputs[i-1:i+1]
        seq=tuple(previous['cameras'][k]['sequence'] for k in roles)
        assert previous['stamp']<t<previous['predicted_ns']<chosen['predicted_ns']
        available=sorted({x['host_monotonic_ns'] for stream in frames for x in stream
                          if t<=x['host_monotonic_ns']<=chosen['stamp']})
        usable=set()
        for now in available:
            groups=[[f for f in stream if f['host_monotonic_ns']<=now][-24:] for stream in frames]
            w=latest_window(groups,seq)
            if len(w)==8 and stamp_of(w[-1])>=t:
                usable.add(stamp_of(w[-1]))
        assert chosen['stamp'] in usable and max(usable)<previous['predicted_ns']
        result.append(dict(previous_frame=ms(previous['stamp']-t),previous_prediction=ms(previous['predicted_ns']-t),
          previous_receipt=ms(received[previous['stamp']]-t),possible_full_endpoints=sorted(ms(z-t) for z in usable),
          selected=ms(chosen['stamp']-t),next_prediction=ms(chosen['predicted_ns']-t),
          next_receipt=ms(received[chosen['stamp']]-t),
          between_predictions=ms(chosen['predicted_ns']-previous['predicted_ns'])))
    assert len(result)==3
    return dict(profile=ID,source=digest(Path(__file__)),schedule=digest(station/'i1_schedule.py'),
         site=digest(path),inputs=digest(folder/'inputs.jsonl'),cameras={k:digest(q)for k,q in camera.items()},
         attempts_ms=result,hardware_commands=0)


if __name__=='__main__':
    record(D/'confirm_delay.json',analyze(Path(sys.argv[1]),Path(sys.argv[2])))
