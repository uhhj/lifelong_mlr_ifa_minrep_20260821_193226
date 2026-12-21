"""Avoid mixing earlier carry accelerations into a newly predicted stationary action.
Keep the head's own expected action for the open-and-wait component and use the
joint smoothing residual on moving components. All coefficients are model probabilities."""
from final5 import *
from heldout5 import assess as score,stats as calculate
def combine_residual(smoothed,raw,prob):
    return smoothed+(raw-smoothed)*prob[...,1:2]
def blended(u,x,net):
    v=final_output(u,x,net)
    ids=v['ix'];a=v['smoothed'];r=v['unsmoothed']
    a[ids,:6]=combine_residual(a[ids,:6],r[ids,:6],v['probs'])
    return v
def compare(sp,n):
    b=bank(sp);rows=[]
    for e,u,x,ix in variant(sp):
        p=blended(u,x,n)
        cur=score(b,u,x,ix,p['smoothed'],n)
        rows.append(cur)
    return dict(rows=rows,summary=calculate(rows))
def choose():
    init()
    y=compare('val',restore())
    original=get('end_hold')['val']['stats']['new']
    a=y['summary']
    emit('WAIT',original['waiting_motion'],a['waiting_motion'],'early',original['nz'],a['nz'],'rise',original['up'],a['up'])
    # Decision concerns an offline comparison, no runtime threshold is introduced.
    wins=bool(a['waiting_motion']<original['waiting_motion'] and a['nz']<=original['nz'] and a['lift']>=original['lift'])
    out('consistency',dict(val=y,original=original,wins=wins,package=sha(D/(KEY+'.pt'))))
    emit('selected',wins)
if __name__=='__main__':choose()
