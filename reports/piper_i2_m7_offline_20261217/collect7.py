"""Recheck original hashes and collect lightweight outcomes only."""
from features import *
def main():
    def read(k):return rd(D/(k+'.json'))
    e={k:read(k) for k in ['preflight','smoke','selection','held','baseline','fit7']}
    snap=snapshot()
    assert all(e['preflight'][k]==v for k,v in snap.items())
    e['station_unchanged']=True
    for k in ['meas','cmd']:
        h=read(k)
        assert len(h)==60 and min(h,key=lambda x:x['score'])==e['selection'][k]
        assert sha(D/(k+'.pt'))==e['held'][k]['sha']
    assert sha(D/'ref7.npz')==e['fit7']['sha']
    sim=read('sensitivity_v2');p=read('paired');reg=read('regular');c=read('continuity')
    ab=read('reference_only')
    e['ablation']=ab['test']
    flow=read('flow')
    e['flow']={k:v for k,v in flow.items()if k!='runs'}
    a=read('anchors');b=read('anchors_flow')
    for key in ('M6','cmd','meas'):assert a[key]==b[key]==e['held']['common'][key]
    e['common']=dict(**a,flow=b['flow'])
    e['runs']=[]
    assert len(flow['runs'])==len(F)==9
    def short(o):
        return [o.get(k)for k in ('travel','low_z','peak_y','raw5max','guard')]if o.get('changed')else None
    def pair(o):
        if o is None:return None
        return {k:[o[k][s]for s in ('n','pred_ok','step_ok')] if o[k] else [0]*3 for k in ('lift','align','push')}
    for i,(v,r,f)in enumerate(zip(p,ref6,F)):
        assert sha(f)==r['sha'] and r['n']==v['steps']
        z=flow['runs'][i]
        record=dict(k=i+1,time=v['t'],log_sha=r['sha'],steps=r['n'],release=v['release'],budget=r['budget'],inside=r['block_inside'],visual=r['visual_outcome'],actual_mm=r['rise'][2]if r.get('rise')else None)
        record['paired']={k:pair(v[k])for k in ('M6','meas','cmd')}
        record['paired'].update(mixed=pair(reg[i]['paired']),flow=pair(z['paired']),reference=pair(ab['runs'][i]['paired']))
        for g in ['0.26','0.4']:
            row={k:short(sim[k][g][i]) for k in ('M6','meas','cmd')}
            row.update(mixed=short(reg[i][g]),flow=short(z[g]))
            if g=='0.26':row.update(reference=short(ab['runs'][i]['sim']))
            record[g]=row
        if v['release']<r['n']:
            w=z['0.26']
            record['continuous']={k:c[k][i]for k in ['M6','mixed']}
            record['continuous']['flow']={k:w[k]for k in c['mixed'][i]}
            record['flow_before_after']=[w['before'],w['after']]
        e['runs'].append(record)
    x=[]
    for m in marks:
        if m['split']=='train':
            u,l,j,k,b=landmarks(m)
            y=fk(state[[j,k],:6].astype(float))[0]
            x.append([*y[0],*y[1],y[1,1]-y[0,1]])
    e['train_median']=field(np.median(x,0))
    put('evidence.json',e)
    print('verified',len(e['runs']),e['common']['flow'])
if __name__=='__main__':main()
