import sys,json,time,numpy as np,torch,runner
result={}
for key,p in runner.PROFILES.items():
    if p.get("predictor")!="b3_state5":continue
    live=runner.load_policy(p)
    assert live.graph is not None
    center=live.rows[-1]
    graph=live.graph
    rng=np.random.default_rng(626)
    ts=[[],[]]
    for k in range(8):
        images=rng.integers(0,256,(1,8,2,3,144,192),dtype=np.uint8)
        live.rows[:,6]=np.arange(8)+25.+k
        outputs=[]
        for n,x in enumerate([None, graph]):
            live.graph=x
            t=time.perf_counter()
            outputs.append((live._rollout(images,center,center),live.intents))
            ts[n].append(round((time.perf_counter()-t)*1e3,2))
        np.testing.assert_array_equal(outputs[0][0],outputs[1][0])
        assert outputs[0][1]==outputs[1][1]
    result[p['group']]=dict(eager_ms=ts[0],graph_ms=ts[1],matched=8)
    del live,graph
print(json.dumps(result))
