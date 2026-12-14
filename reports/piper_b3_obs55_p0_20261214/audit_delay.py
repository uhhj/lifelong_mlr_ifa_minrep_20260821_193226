"""Evaluate the locked model again. Explicitly record any change to approach direction."""
from score_delay import *
def audit():
    lock=read(O/'locked.json')
    assert lock['code']==T.file_hash(O.parent/'score_delay.py')
    assert lock['val']==T.file_hash(O/'val.json')
    val=read(O/'val.json')
    chosen=min(val[1:],key=lambda r:(r['objective'],r['epoch']))
    assert chosen['sha']==lock['weight']
    ds=tr.Dataset('J')
    front=model(ds,False)
    post=model(ds,True)
    load_branch(post,'OBS',35)
    data=prep(episodes(ds,'test'),front,post)
    shifted=[]
    for ep in data:
        obs=ep['obs'].copy()
        m=ep['marker']
        mask=(ep['ids']>=m['hold'])&(ep['ids']<m['release'])
        obs[mask,6]=float((30-post.state_center[6])/post.state_scale[6])
        shifted.append(dict(ep,obs=obs))
    results=[]
    changes=[]
    refs={}
    for e in [0,lock['epoch']]:
        sha=select(post,e)
        row=dict(epoch=e,sha=sha)
        for scope,cache in [('recorded',data),('width30',shifted)]:
            lanes=predict_lanes(cache,post)
            if not e:
                refs[scope]=lanes
            else:
                for a,b in zip(lanes,refs[scope]):
                    for (idx,x,g,j),(idx0,x0,g0,j0) in zip(a['blocks'],b['blocks']):
                        assert (idx,j)==(idx0,j0) and np.array_equal(g,g0)
                        if not j:assert np.array_equal(x,x0)
                        elif idx+8<=a['e']['marker']['close'] and not np.array_equal(x,x0):
                            changes.append([scope,int(a['e']['marker']['rank']),int(a['offset']),int(idx)])
            row[scope]=evaluate(cache,ds,post,'P0hold',e)['summary']
            if e:
                for k in ['close','release','hold','reopen','early']:assert row[scope][k]==results[0][scope][k]
        row['objective']=.5*(objective(row['recorded'])+objective(row['width30']))
        results.append(row)
    ref=read(D/'scores/test_OBS_035.json')['summary']
    for k in RATES:assert results[0]['recorded'][k]==ref[k]
    T.json_write(O/'scored.json',dict(lock=lock,observed=results,split_counts=[50,8,8],
        changed_post_before_demo_close=changes,identical_front_and_jaw=True))
    print(results[-1]['recorded'],changes,flush=True)
if __name__=='__main__':audit()
