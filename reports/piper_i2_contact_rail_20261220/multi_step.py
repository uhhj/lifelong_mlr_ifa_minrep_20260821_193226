"""Original command map and independent 3/6-update response, fixed observations."""
from replay_rail import *
from short_response import Trace,forecast,samples,calibration,kernel
from motion_history import describe
def simulate(names):
    prep(False)
    train=samples('train');valid=samples('val')
    w,f=kernel(train)
    assert f==val('scales_plan')['kernel']
    meta=priv('centered_comparison_private')['profiles']
    traces=[Trace(Recorded(i).sent,g['windows']['gripped'])for i,g in enumerate(meta)]
    old=[previous_cache('centered',i)for i in range(6)]
    checks={str(n):{tag:calibration(g,w,n)for tag,g in [('val',valid),('five',traces[:5]),('m7',traces[5:])]}for n in (3,6)}
    roles=['hold','middle','sides','empty','opening','reference','closing','late_open']
    memo={}
    for name in names:
        assert [r['windows']for r in val(name+'_series_private')['profiles']]==[r['windows'] for r in meta]
        candidate=[cached(name,i)for i in range(6)]
        out=dict(name=name,weight=val(name+'_replay')['weight'],train=len(train),val=len(valid),
             checks=checks,kernel=f,simulation={},code=sha(Path(__file__)))
        for steps in [3,6]:
            for mode in ['paired','anchored']:
                pack={}
                for segment in roles:
                    groups=[[],[]]
                    for i,label in BOOK[segment]:
                        for j,inputs in enumerate([old,candidate]):
                            key=(i,label,steps,mode,name if j else 'rail')
                            if key not in memo:
                                memo[key]=forecast(traces[i],inputs[i],w,steps,mode,meta[i]['windows'][label])
                            d=memo[key]
                            if d is not None:groups[j].append(d)
                    def stack(j,k):return np.concatenate([v[k]for v in groups[j]])
                    a,b=stack(0,'ok'),stack(1,'ok')
                    common=a&b
                    row=dict(total=len(a),errors=[int(sum(~a)),int(sum(~b))],usable=int(sum(common)))
                    for j,k in enumerate(['rail','candidate']):
                        row[k]=[describe(stack(j,field)[common])for field in ['measured','command']]
                        row[k+'_parts']=[describe(v['measured'][v['ok']&t['ok']])for v,t in zip(groups[j],groups[1-j])]
                    pack[segment]=row
                out['simulation'][mode+'_'+str(steps)]=pack
                if steps==6 and mode=='paired':
                    print(name,pack['hold']['rail'][0],pack['hold']['candidate'][0],pack['empty']['candidate'][0],flush=True)
        assert clean()
        save(name+'_multi',out)
    print('PASS RESPONSE',flush=True)
if __name__=='__main__':simulate(sys.argv[1:])
