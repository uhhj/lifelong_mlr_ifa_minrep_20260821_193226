"""Replay start permission with synthetic completion receipts; never sends a reset."""
from pathlib import Path
import json
import sys
import numpy as np
from record_start import RecordingStart, Reference, TASKS

MS=1_000_000


def gate(ref):
    return RecordingStart(ref,2.0,0.5,300*MS,100*MS)


def check(cache):
    meta=json.loads((cache/'metadata.json').read_bytes())
    state=np.load(cache/'state.npy',mmap_mode='r')
    stamps=np.load(cache/'stamps_ns.npy',mmap_mode='r')
    dec=next(e for e in meta['episodes'] if '_163019_' in e['id'])
    q=tuple(np.rad2deg(state[dec['start'],:6].astype(float)))
    ref=Reference('archive-fixture-only',q,True)
    missing=gate(None)
    assert missing.request('B1',0) is None
    assert gate(Reference('unapproved',q)).request('B1',0) is None
    def sequence(task,variant):
        g=gate(ref);ticket=g.request(task,0)
        assert ticket and g.request(task,0) is None
        time=0
        if variant!='no_finish':
            chosen=ticket if variant!='old_ticket' else ('old',)
            g.acknowledge_reset(chosen,0,variant!='not_handed_back')
        accepted=[]
        for i in range(1,15):
            time=i*33*MS
            feedback=np.array(q)
            stamp=time
            control=True
            if variant=='off_target': feedback[1]+=3
            if variant=='oscillating': feedback[2]+=.4*(-1)**i
            if variant=='stale': stamp-=120*MS
            if variant=='gap' and i>=7: time+=250*MS;stamp=time
            if variant=='out_of_order' and i==7: stamp-=100*MS
            if variant=='nonfinite' and i==8: feedback[0]=np.nan
            if variant=='changed_reference' and i==6:g.reference=Reference('new',q,True)
            if variant=='stream_fault' and i==6:control=False
            if g.sample(ticket,stamp,time,feedback,control,variant=='stop' and i==6):
                accepted.append(i)
        return accepted
    cases={}
    for variant in ('good','no_finish','old_ticket','not_handed_back','off_target','oscillating','stale','gap',
                    'out_of_order','nonfinite','changed_reference','stream_fault','stop'):
        result=sequence('B1',variant)
        assert result==([11] if variant=='good' else []),(variant,result)
        cases[variant]=result
    tasks={t:sequence(t,'good') for t in sorted(TASKS)}
    assert all(v==[11] for v in tasks.values())
    # Historical episodes have no reset completion receipt. Forge one ONLY for
    # the isolated feedback component to quantify its behavior, not acceptance.
    live=[]
    for e in meta['episodes']:
        first=e['start']; stamp0=int(stamps[first])-1
        props={}
        for acknowledgement in (False,True):
            g=gate(ref); ticket=g.request('B1',stamp0)
            if acknowledgement: g.acknowledge_reset(ticket,stamp0,True)
            hit=None
            for i in range(first,e['stop']):
                ns=int(stamps[i]);elapsed=(ns-stamp0)/1e9
                if elapsed>1:break
                angles=np.rad2deg(state[i,:6].astype(float))
                if g.sample(ticket,ns,ns,angles):
                    hit=round(elapsed,4);break
            props['simulated_receipt' if acknowledgement else 'actual_no_receipt']=hit
        live.append(dict(id=e['id'],**props))
    assert all(r['actual_no_receipt'] is None for r in live)
    return dict(offline_only=True,example_thresholds=dict(tolerance_deg=2,stable_spread_deg=.5,stable_ms=300,max_age_ms=100),
                synthetic=cases,tasks=tasks,archive_attempts=len(live),
                archive_accepted_without_receipt=0,
                archive_first_second_with_synthetic_receipt=[r for r in live if r['simulated_receipt'] is not None])


if __name__=='__main__':
    cache,dest=map(Path,sys.argv[1:])
    dest.write_text(json.dumps(check(cache),indent=2))
