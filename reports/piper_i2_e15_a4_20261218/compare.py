"""Eval after locking A4, using the A2 evaluator, raw timestamps and matched faults."""
from field_setup import *
import replay_heads as rep
import stress as probe

def state_audit():
    token=check_lock()
    valid_refs()
    assert read(D/'field_index.json')['lock']==token
    assert read(D/'demonstrations.json')['lock']==token
    return token

def extended(db,u,g,matched,i,record):
    t=array(db['times']).astype(float)
    target=array(db['cmd'])
    piv=archived.boundaries(target)
    early=g[:piv[0]]!=55
    intervals=rep.runs(early)
    ms=[rep.time_ms(t,int(b),int(a))for a,b in intervals]
    cont=0
    for k in range(int(piv[0])-1,-1,-1):
        if g[k]==55:break
        cont+=1
    outcome=dict(i=i,early_ms=round(sum(ms),3),longest_ms=max(ms+[0.]),final_run=cont,
                 side_early=int(early.sum())-cont,first_grip_available=bool((g[piv[0]:piv[0]+18]==5).any()))
    if i<3:return outcome,[]
    z,states,pred,stages=rep.decode_main(u,db,matched)
    assert np.array_equal(g,pred)
    facts=[]
    for obj,(tag,(c,j,b)) in enumerate(archived.profile(piv).items()):
        window=record[tag];w=array(db['width'])
        op=g[j:min(j+45,b)]==55
        if op.any():
            stats=probe.stats(g,t,j,b,w)
        else:
            stats=dict(rows=0,longest=0,episodes=0,single=0,three=0,ms_total=0.,ms_longest=0.,
                before_rise=False,at_rise=False,before_rise_rows=0,after_rise_rows=0,early_reversal=False,
                until_close=False,first_delay_ms=None,repeat_mm=[])
        assert window['normal']['opened']==bool(op.any())
        entry=dict(i=i,key=tag,post=stats,levels=[])
        for lag in [0,3,6,9,12]:
            cr=rep.fork(u,db,matched,z,states,c,min(c+45,j),0,override=2,omit=lag)[0]
            opf=rep.fork(u,db,matched,z,states,j,min(j+45,b-6),1,override=obj,omit=lag)[0]
            assert len(cr)>lag+12 and len(opf)>lag+12
            entry['levels'].append(dict(lag=lag,close=probe.challenge(cr,rep.MM[obj],lag),
                                            release=probe.challenge(opf,55,lag)))
        facts.append(entry)
        seq=g[j:min(j+45,b)]
        closing=rep.first((seq!=55)&(np.cumsum(seq==55)>0))
        rise=j+window['rise']
        ontime=rep.first(g[c:c+(18 if obj==0 else 15)]==rep.MM[obj])
        firstwrong=j+closing if closing is not None else None
        outcome[tag]=dict(close_ms=rep.time_ms(t,c+ontime,c) if ontime is not None else None,
            gap_response_ms=rep.time_ms(t,rise,j),before_response_ms=rep.time_ms(t,rise,firstwrong)if closing is not None else None,
            before_next_ms=rep.time_ms(t,b,firstwrong)if closing is not None else None,
            misplaced_before_next=bool(stats['until_close']))
    return outcome,facts

@torch.inference_mode()
def run(s):
    src.ch.setup()
    verify(s);ctx=init_stage(s)
    token=state_audit()
    prior=read(D/'field_index.json')
    original=np.load(BASE/'paths_private.npz')
    assert sha(BASE/'paths_private.npz')==read(BASE/'replay.json')['paths']
    ref=read(src.CHAIN/'comparison.json')['chain']
    results=dict(lock=token,index=sha(D/'field_index.json'))
    paths={}
    for name in ['A2','A4']:
        u=Runner(baseline(ctx) if name=='A2'else reload(ctx))
        stress={};extra={}
        for variant in ['matched','causal']:
            matched=variant=='matched'
            stress[variant]=[];extra[variant]=[];rows=[]
            key=name+'_'+variant
            for i,meta in enumerate(prior['logs']):
                db=database(i,name=='A4')
                record,g=rep.evaluate_record(u,db,i,matched,ref)
                assert set(g)<={5,30,55}and len(g)==meta['length']
                assert digest(array(db['arm']))==meta['arm_sha']
                if name=='A2':assert np.array_equal(g,original[key+str(i)])
                if not matched:
                    other=paths[name+'_matched'+str(i)]
                    record['changes']=int((g!=other).sum())
                    record['binary_changes']=int(((g==55)!=(other==55)).sum())
                rows.append(record)
                paths[key+str(i)]=g
                info,tests=extended(db,u,g,matched,i,record)
                extra[variant].append(info)
                stress[variant].extend(tests)
            stats=dict(records=rows,totals=rep.aggregate(rows))
            if name=='A2':assert stats==read(BASE/('field_'+key+'.json'))
            save('field_'+key,stats)
            results[key]=sha(D/('field_'+key+'.json'))
            v=stats['totals']
            print(key,'early',v['early'],'strict',v['handle']['strict'],v['block']['strict'],'lost',
                  v['handle']['lost'],v['block']['lost'],'reverse',v['block']['all_reverse'],flush=True)
        if name=='A2':assert stress==read(BASE/'durations_A2.json')
        save('durations_'+name,stress)
        save('timing_'+name,extra)
    np.savez(D/'paths_private.npz',**paths)
    results['paths']=sha(D/'paths_private.npz')
    assert state_audit()==token
    verify(s)
    save('replay',results)
    print('done',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
