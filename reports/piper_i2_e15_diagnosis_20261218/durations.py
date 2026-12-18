"""Paired target-history and duration probes on fixed observations only."""
from archived import *
sys.path.insert(0,str(CHAIN))
from chain_utils import details,audit

def spans(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)

def longest(mask):
    return max([int(j-i)for i,j in spans(mask)]+[0])

def evidence(d,obs,j,b,t0):
    # Consecutive feedback rows above this change count from the first pair.
    width=obs[j:b]
    t=d[j:b]
    sel=first_pair(t,width-width[0]>=1.)
    if sel is None:return None
    return dict(delta_ms=rounded((t[sel]-t0)/1e6),rows=int(sel),past8=bool(sel>=8),past18=bool(sel>=18))

def summarize():
    t=np.load(CACHE/'stamps_ns.npy');w=np.load(CACHE/'state.npy')[:,6]
    gap=np.load(CACHE/'gap_after.npy')
    ok=np.load(CACHE/'gripper_valid.npy')
    demo=details('train')
    counts={}
    for offset,k in [(0,'handle'),(2,'block')]:
        ps=[]
        for ix,e,_ in demo['es']:
            c,j,b=e[offset:offset+3]
            v=evidence(t,w,j,b,t[j])
            assert v
            sel=np.arange(j,min(j+v['rows']+1,b))
            if gap[sel[:-1]].any()or not ok[sel].all():continue
            ps.append(v)
        counts[k]=dict(valid=len(ps),rows=dist([x['rows']for x in ps]),
            past8=sum(x['past8']for x in ps),past18=sum(x['past18'] for x in ps))
    return counts

def scan():
    z=np.load(CHAIN/'field_private.npz')
    ref=read(CHAIN/'comparison.json')['chain']
    timing=read(ROOT/'response.json')['field']
    items=[]
    for i,row in enumerate(ref):
        g=goals(row)
        cmd=z[f'g{i}'];t=z[f't{i}'];w=z[f'q{i}']
        p=z[f'chain{i}'].argmax(-1)
        assert len(cmd)==len(g)==len(p)==len(w)==len(t)
        c=int(boundaries(cmd)[0])
        r=dict(i=i,n=len(g),before=c,
            early_runs=[int(b-a) for a,b in spans(g[:c]!=55)],
            early_outside=[int((g[:c-h]!=55).sum())for h in (0,3,6,12)],
            max_outside=[longest(g[:c-h]!=55)for h in (0,3,6,12)])
        def branches(k):
            # Predicted class with given previous target of 5, 30, 55.
            return [int(a) for a in p[k]]
        r['early_if_changed']=[branches(a)for a,b in spans(g[:c]!=55)]
        if i>=3:
            for key,(c,j,b) in profile(boundaries(cmd)).items():
                k='handle'if key=='handle'else 'cube'
                goal=5 if k=='handle'else 30
                ready=c+(18 if k=='handle'else 15)
                after=min(b,j+45)
                hit=np.flatnonzero(g[j:after]==55)
                assert len(hit)
                l=int(j+hit[0])
                active=row[k]['qualified']
                end=b-6
                nxt=np.flatnonzero(g[l:after]!=55)
                idx=l+int(nxt[0])if len(nxt)else None
                assert (idx is not None)==row[k]['real']['reclose']
                false=np.flatnonzero(g[ready:j]==55)
                av=timing[i][key]
                r[key]=dict(qualified=active,one_rows=int(row[k]['rise']),
                    open_delay_rows=int(l-j),
                    hold_open_advance_ms=None if not len(false)else rounded((t[j]-t[ready+false[0]])*1000),
                    hold_open_rows=int(len(false)),longest_false_open=longest(g[ready:j]==55),
                    max_early_reclose=longest(g[l:min(after,end)]!=55),
                    max_to_next=longest(g[l:end]!=55),beyond_45=bool((g[j+45:end]!=55).any()),
                    max_all=longest(g[l:after]!=55),
                    active_reversal_ms=None if idx is None else rounded((t[idx]-t[l])*1000),
                    first_reversal=None if idx is None else branches(idx),
                    at_open=branches(l),at_next_ref=branches(b),reversal_count=int(len(spans(g[l:after]!=55))),
                    actual_delta_before_1=av['one'])
                if idx is not None:
                    assert abs(r[key]['active_reversal_ms']-av['chain']['open_until_close_ms'])<.001
                if active and idx is not None:
                    assert p[idx,2]==0
                r[key]['stable_rise']=bool((g[l:j+row[k]['rise']]==55).all())
                r[key]['correct_late']=bool(any((g[k2:k2+8]==(30 if key=='handle'else 5)).all() for k2 in range(b-8,b+16)))
        items.append(r)
    return items
if __name__=='__main__':
    validate();audit();dump('durations.json',dict(train=summarize(),field=scan()))
    print('done')
