"""Replay the original prefix decisions on recorded features. This cache is evaluation-only."""
from common41 import *
def case(i):
    src=priv(i);base=src.with_suffix('')
    s=[json.loads(b)for b in src.open('rb')if b.strip()]
    u=[z for z in s if z.get('sent')]
    d={v['stamp']:v['plan'] for b in (base/'inputs.jsonl').open('rb') if b'"execute"' in b and (v:=json.loads(b)).get("mode_at_query")=='execute'}
    r=[d[z['stamp']]for z in u]
    extra={}
    for key in ['handoff_span_mm','handoff_feedback_mm','pick4_parent_goal','pick4_parent_stage']:
        extra[key]=np.array([x[key] for x in r])
    extra['mode0']=np.array([x['handoff_mode'] for x in r])
    extra['logits']=np.array([x.get('handoff_logits') or [np.nan,np.nan] for x in r])
    extra['pre']=np.array([x.get('handoff_parent_target')or x.get('pick4_parent_target')or a['p'][:6]for x,a in zip(r,u)])
    with np.load(D/('field%d.npz'%i)) as h:
        extra.update({k:h[k] for k in h.files if k!='views'})
    assert np.array_equal(extra['u'],[x['p'] for x in u])
    put('lite%d'%i,**extra)
    emit(i,len(r))
if __name__=='__main__':
    for i in range(1,13):case(i)
    emit('COMPLETE')
