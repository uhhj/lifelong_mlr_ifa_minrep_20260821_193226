"""Lock the ranking on the predefined validation examples.
All heuristic scores are used for comparison only, never to reject or modify a policy action."""
from plant5 import *
VALID=[('normal',.46,1,1.),('slow',.35,2,1.65),('unresponsive',.62,1,None)]
BOARDS=['board','paired_board','precise_board']
def severe(b,x,net):
    # Previously requested release with a delayed mechanical response on each held-out demonstration.
    # Keep the actual future image sequence (including withdrawal). Change width alone.
    indices=[];departs=[]
    for e,ix in enumerate(episodes(b)):
        l=b['landmarks'][e,4]
        now=ix[(b['j'][ix]>=l)&(b['j'][ix]<l+34)&b['valid'][ix]]
        indices.extend(now)
        departs.extend(b['j'][now]-l)
    idx=np.array(indices)
    rows=[]
    for width in (34.,47.,49.):
        w=x['w'][idx]*0+width
        v=pack_input(x['hist'][idx],w,x['goal'][idx],x['base'][idx],x['jaw'][idx],np.ones(len(idx),int),x['vis'][idx])
        d,c,p=forward(net,v)
        s=np.linalg.norm(d[:,:3],axis=1)
        rows.append(dict(width=width,n=len(c),retained=np.mean(c==1),motion=np.mean(s),up=np.mean(d[:,2]>2.),
            unlikely=np.mean(p[:,2]+p[:,3]),down=np.mean(d[:,2]<-2.),drift=np.mean(abs(d[:,0]))))
    return rows
def cost(q,sim,stress):
    o=q['observed'];f=q['probes']
    r=sim['rows'];N=len(r)
    # Compare posture and release accuracy together, do not reward immobility.
    partial=0.
    for u in r:
        if not u['command'] or u['fault']!=None:
            partial+=85.;continue
        partial+=u['xy']+.58*abs(u['z'])+.75*u['speed']+2.*u['wait_xy']+abs(u['down'])+1.5*u['prelift']
        partial+=50*int(u['reclose'])+18.*int(u['preset']!='unresponsive'and(u['up']is None or u['up']<8.))
    late=np.sum([abs(z['first_minus_intent'])for z in o['episodes']])/8.
    accuracy=(q['score']-2.*o['lift_before']-.4*late)
    # The delayed stress includes intentionally contradictory inputs. Its influence is lower than real observations.
    wrong=np.mean([25.*(1-t['retained'])+5.*t['motion']+15.*t['up']for t in stress])
    return accuracy-partial/N-wrong*.32
def rank(boards,output,nt=2):
    init();state()
    pools={}
    for board in boards:
        v=get(board)
        assert v['sp']=='val'
        for r in v['rows']:
            pools.setdefault(r['name'],[]).append(r)
    cases=collect('val',VALID,'air')
    b=bank('val');x=prior_data(b,prefix('val'))
    full=[]
    for tag,by in pools.items():
        for v in by[:nt]:
            n=load_net(tag,v['step'])
            z=measure(n,cases,206)
            high=severe(b,x,n)
            score=cost(v,z,high)
            v=dict(v,trial=z,stress=high,ranking=score)
            full.append(v)
            emit(*brief(v)[:3],round(score,2),small(z['summary']))
    full.sort(key=lambda v:-v['ranking'])
    out(output,dict(count=sum(len(z)for z in pools.values()),shortlist=len(full),rows=full,sp='val',boards=boards))
    emit('BEST',full[0]['name'],full[0]['step'],round(full[0]['ranking'],3))
def small(x):
    return [int(x.get(k,0))for k in ['fault','opened','centered','drift','raised']]+[round(float(x[k][1]),2)if k in x else None for k in ['xy','z','wait_xy','prelift','at'] if k!='up'or isinstance(x[k],np.ndarray)]
if __name__=='__main__':rank(BOARDS,'ranked')
