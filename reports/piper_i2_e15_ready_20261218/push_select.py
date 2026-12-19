"""Secondary selection. No inference on test or reserve until the extension ranking is fixed."""
from check_fixed import *
from archived import boundaries
PUSH_KEYS=['A22','A23','A24']
def press(g,events,j):
    # Evaluate the first command for the push, stability and timing. All
    # tolerances are metrics only. A later manually demonstrated retry is noted.
    l,b=events[3:5]
    early=j>=l
    leave=np.flatnonzero(early&(g==55))
    t=-1 if not len(leave)else j[leave[0]]
    contacts=np.flatnonzero((j>t)&(g!=55))if len(leave)else np.array([],int)
    error=None;lost=False;target=None
    if len(contacts):
        a=contacts[0];error=int(j[a]-b);target=int(g[a])
        end=events[5]if len(events)>5 else j[-1]+1
        lost=bool((g[(j>=j[a])&(j<end)]!=5).any())
    timely=bool(error!=None and -6<=error<12 and target==5)
    return dict(offset=error,mm=target,timely=timely,lost=lost,subsequent=len(events)-5,
                stable=bool(timely and not lost),released=bool(len(leave)))
def presses(db,d,r):
    ix,lens,_,_=gather_plan(d)
    ix=torch.as_tensor(ix,device='cuda')
    x=db['x'][0,ix]
    w=observations(x)
    state,_=r.decode(encode_seq(r.m,x,w),w,db['stage'][0,ix],db['times'][ix])
    out=[]
    for i,(k,e,_)in enumerate(d['es']):
        g=MM[array(state[i,1:len(k)+1,0]).astype(int)]
        ok=d['ok'][k]
        out.append(press(g[ok],e,d['j'][k][ok]))
    return out
def fieldpress(name):
    a=ROOT/('private_'+name+'.npz')
    assert sha(a)==read(ROOT/('regression_'+name+'.json'))['paths']
    paths=np.load(a);cases=[]
    for i in range(3,8):
        db=database(i,True)
        e=boundaries(array(db['cmd']))
        g=paths['causal'+str(i)]
        cases.append(press(g,e,np.arange(len(g))))
    return cases
@torch.inference_mode()
def choose(s):
    src.ch.setup();audit(s);check()
    assert not (ROOT/'push_selection.json').exists()
    ctx=init_stage(s)
    db,d=split('val')
    metrics={}
    for key in PUSH_KEYS:
        parent=read(ROOT/(key+'.json'))
        verify=read(ROOT/('smoke_'+key+'.json'))
        assert verify['sampler']==read(ROOT/'preflight.json')['sampler']
        assert len(parent['history'])==30 and parent['updates']==2430 and max(parent['history'],key=rank)==parent['best']
        if key!='A22':
            cfg=parent['configuration']
            assert cfg['previous_lock']==TOKEN and cfg['continuation']==sha(ROOT/'A22.pt')
            assert all(sha(ROOT/p)==h for p,h in cfg['extra_training'].items())
        m=model(ctx,key);r=Runner(m)
        val=DemoEval(db,d).run(r,record=True)
        assert val==parent['validation']
        replay=read(ROOT/('field_'+key+'_causal.json'))['totals']
        control=read(ROOT/('durations_'+key+'.json'))['causal']
        success=[sum(a[q][1]for row in control for a in row['levels'])for q in ['close','release']]
        test1=presses(db,d,r);test2=fieldpress(key)
        allpress=test1+test2
        counts=val['counts']
        # First preserve complete pairs and a clean approach. Among those,
        # prefer a stable push, then fewer premature push frames. Break ties
        # by combined correction and the original validation metric.
        rank_key=[counts['full']+replay['full_both'],-replay['early'],
                    sum(int(x['stable'])for x in allpress),
                    -sum(max(0,-x['offset'])if x['offset']!=None else 45 for x in allpress),
                    sum(success)+counts['kept'],val['score']]
        metrics[key]=dict(val=test1,archives=test2,correction=success,rank=rank_key,
            epoch=parent['best']['epoch'],weight=parent['weight'],report=sha(ROOT/(key+'.json')))
        print(key,rank_key,flush=True)
    best=max(PUSH_KEYS,key=lambda k:metrics[k]['rank'])
    output=dict(name=best,scored=metrics,head=metrics[best]['weight'],epoch=metrics[best]['epoch'],selection=TOKEN,
        arm=PIN,source=sha(Path(__file__)),reserve_comparison=['A2','A4','A10','A22',best])
    save('push_selection',output)
    audit(s)
    print('selected',best)
if __name__=='__main__':choose(Path(sys.argv[1]))
