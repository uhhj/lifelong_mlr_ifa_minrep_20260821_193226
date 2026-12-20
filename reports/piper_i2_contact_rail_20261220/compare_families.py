"""Development comparison, NOT an independent test on the six field recordings."""
from lineage import *
FAMILIES=['scales','width','recent','wide','axes','local','history','intermediate']
def plans():
    return {k:f for f in FAMILIES for k in val(f+'_plan')['plans']}
def short(d):
    return [d[k]for k in ['n','down','side','up','out2','straight','mean','mean_abs']]
def describe(name):
    src=name if name!='rail'else 'local'
    key='candidate' if name!='rail'else 'rail'
    one=val(src+'_replay')['groups'][key]
    cold=val(name+'_cold')['total']
    six=val(src+'_multi')['simulation']
    records=val(src+'_series_private')['profiles']
    approaches=[r['both'][key]['near']for r in records[:5]]
    advance={v:sum(r[v][0]for r in approaches)for v in ['negative','positive']}
    advance.update(forward=sum(r['pre_forward']for r in approaches),lift=sum(r['pre_up5']for r in approaches))
    m=records[5]['both'][key]['motion']
    hist=val(name+'_done')if name!='rail'else None
    valid=hist['metrics'] if hist else val('scales_plan')['before']
    return dict(approach=advance,hold={k:short(d)for k,d in one['hold'].items()},empty=short(one['empty']['raw']),
        matched=short(one['empty']['matched']),reference=m['handle']['out'],
        before=valid['approach']['shift'],after=valid['after']['shift'],archived=valid['empty']['norm'],
        loaded=six['paired_6']['hold'][key][0],against_lag=six['anchored_6']['hold'][key][0],
        lost=six['paired_6']['empty'][key][0],sent=six['paired_6']['empty'][key][1],
        successful=six['paired_6']['reference'][key][0],
        rest=cold['hold'][0],rest_lost=cold['empty'][0],rest_reference=cold['reference'][0])
def parts(r):
    # Equal task definitions across families; penalties are descriptive
    # choices for offline model comparison. No term is used at runtime.
    def straight(row):
        n,d,x,u,y,ok,avg,ab=row
        return (1.45*d+1.04*u+.6*x+.9*(n-y)+.55*(n-ok))/n+.066*ab[2]+.032*ab[0]
    def residual(row):
        n,d,x,u,y,ok,avg,ab=row
        return (1.25*y+.43*x+.72*(u+d))/n+.11*ab[1]+.052*(ab[0]+ab[2])
    a=r['approach']
    vs=2.45*(max(0,46-a['negative'])/55+max(0,18-a['positive'])/23)
    vs+=1.9*(576-a['forward']+a['lift'])/576
    vs+=.11*r['before']+.06*r['after']
    maintain=.44*straight(r['successful'])+.19*straight(r['rest_reference'])+1.-r['reference'][0]/r['reference'][1]
    action=.48*straight(r['hold']['raw'])+.38*straight(r['hold']['matched'])+.22*straight(r['hold']['carried'])
    trajectory=.86*straight(r['loaded'])+.36*straight(r['against_lag'])+.73*straight(r['rest'])
    off=.74*residual(r['empty'])+.24*residual(r['lost'])+.32*residual(r['sent'])+.43*residual(r['rest_lost'])
    off+=.062*r['archived']
    return dict(approach=vs,reference=maintain,motion=action,trajectory=trajectory,empty=off)
def run(names):
    table={}
    fam=plans()
    for n in names:
        r=describe(n);terms=parts(r)
        v=val(n+'_done')if n!='rail'else None
        table[n]=dict(family=fam.get(n,'baseline'),step=v['best']['step']if v else 1800,
              weight=v['weight']if v else DIGEST,parts=terms,cost=sum(terms.values()),outcome=r)
    return table
if __name__=='__main__':
    prep(False)
    table=run(['rail',*plans()])
    order=sorted(table,key=lambda n:table[n]['cost'])
    assert clean()
    save('order',dict(rows=table,order=order,code=sha(Path(__file__)),station_ok=clean(),at=clock()))
    print('PASS',[(k,rnd(table[k]['cost'],4))for k in order],flush=True)
