from pathlib import Path
import json,hashlib,sys,statistics
from archive_trace import reduce_case
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
here=Path(__file__).resolve().parent
src=here.parent
man=json.loads((src/'20261117_stage_success_curves/SOURCE_MANIFEST.json').read_bytes())
old={}
for name in [x[10:] for x in man if x.endswith('EVIDENCE.json') and x.startswith(('execution/20261025_ccbp_v3_full/','execution/20261027_c_goal42_43_object41_42_43/'))]:
    f=src/name
    assert sha(f)==man['execution/'+name]
    evidence=json.loads(f.read_bytes())['light']
    for k in [x[:-len('INITIAL_C.json')] for x in evidence if x.endswith('INITIAL_C.json')]:
        name=k.strip('/') or 'GOAL_41'
        d=f.parent/'light'/k
        for l in ('INITIAL_C.json','EPOCHS_C.json','OUTCOMES.json','TEACHER_C_7.json','TEACHER_C_8.json','TEACHER_C_9.json'):
            assert json.loads(evidence[k+l]['text'])==json.loads((d/l).read_bytes())
            assert hashlib.sha256(evidence[k+l]['text'].encode()).hexdigest()==evidence[k+l]['sha256']
        old[name]=reduce_case(d,False)
assert len(old)==6
out={}
for ln in (here/'.local/trace.jsonl').read_text(encoding='utf-8-sig').splitlines():
    a=json.loads(ln)
    case=a['case'];b=old[case]
    flags={k:a[k]==b[k] for k in ['initial','pre','order','counts','pairs','versions','rng_digest','scales','replay']}
    matches=[k for k,(x,y) in enumerate(zip(a['loss_signatures'],b['loss_signatures'])) if x!=y]
    hits=[x==y for x,y in zip(a['stage_action'],b['stage_action'])]
    changecount=sum(x!=y for x,y in zip(a['trajectory_bits'],b['trajectory_bits']))
    out[case]=dict(archive_device=b['device'],repeat_device=a['device'],equal=flags,identical_action_streams_by_stage=hits,
                   first_differing_epoch=None if not matches else [6+matches[0]//100,1+matches[0]%100],
                   changed_binary_outcomes=changecount,
                   historical_C_bits=b['trajectory_bits'],repeat_bits=a['trajectory_bits'])
    print(case, b['device'],[k for k,v in flags.items() if not v],out[case]['first_differing_epoch'],hits,changecount)
assert len(out)==6
(here/'trace_comparison.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n',encoding='utf-8')

