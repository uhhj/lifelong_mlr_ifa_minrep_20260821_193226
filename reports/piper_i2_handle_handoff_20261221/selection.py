"""Select checkpoints by validation-only intent, partial-drawer, and transition measures."""
from fit35 import *
def readnet(name):
    n,step=name.rsplit('_',1)
    p=D/(name+'.pt')
    entry=next(a for a in read(D/('fit_'+n+'.json'))['points'] if a['step']==int(step))
    assert sha(p)==entry['sha']
    ck=load(p); sd=ck['net']
    assert ck['parents']==read(D/'index.json')['parents'] and ck['source']==read(D/'samples_train.json')['digest']
    model=Adapter(ck['mode'],sd['center'].clone(),sd['scale'].clone())
    model.load_state_dict(sd,strict=True)
    return model.requires_grad_(False).eval()
def output(net,a,x=None,origin=None,pr=None):
    x=a['features'] if x is None else x
    return array(net(torch.from_numpy(x),torch.from_numpy(a['progress']if pr is None else pr),
        torch.from_numpy(a['proxy'][:,0]if origin is None else origin)))
def stress(a,mm):
    x=a['features'].copy()
    x[:,3:15]=0.
    x[:,15:23]=mm
    return x
def nice(y):return round(float(y),4)
def scores(a,out,stops,short):
    m=a['mask'];p=a['progress'];r=a['rel'];dis=a['proxy'][:,1]
    n=len(np.unique(a['ep']))
    # These proxies are computed after predictions and never implemented as online constraints.
    cnt=Counter();off=[];passes=[];left=[];b0=[]
    obs=[]
    for ids in phase_episodes(a['ep']):
        i=ids[a['hold'][ids]]
        base=int(i[-1]);b0.append(r[base])
        # The parent may always issue its intact natural release.
        x=i[out[i,0]>0];j=x[0]if len(x)else base
        cnt['base_fallback']+=int(not len(x))
        cnt['early']+=int(r[j]< -5)
        cnt['late']+=int(r[j]>3)
        cnt['on_target']+=int(-5<=r[j]<=3)
        cnt['short_by15']+=int(p[j]<a['proxy'][j,4]-15)
        cnt['narrow_at_release']+=int(a['w'][j]<=a['proxy'][j,0]+1.)
        left.append(max(0,a['proxy'][j,4]-p[j]))
        post=ids[(ids>=j)&(a['until'][ids]<0)]
        go=post[out[post,1]>0]
        h=go[0]if len(go)else post[-1]
        cnt['exit_before_response']+=int(a['w'][h]<a['proxy'][j,0]+2.)
        cnt['exit_late']+=int(dis[h]>3)
        off.append(int(r[j]));passes.append(int(dis[h]))
        for name,y in stops.items():
            w=i[(r[i]<=-4)&(p[i]<=a['proxy'][i,4]-24)&m[i]]
            last=i[(r[i]>=0)&(r[i]<=4)&m[i]]
            cnt[name+'_can_release']+=int(len(last)>0 and (y[last,0]>0).any())
            cnt[name+'_tested']+=int(len(last)>0)
            cnt[name+'_wrong_partial']+=int((y[w,0]>0).any())
            cnt[name+'_premature_exit']+=int((y[last,1]>0).any())
        idx=i[(p[i]>0)&(r[i]<=0)]
        cnt['empty_early']+=int((short[idx,0]>0).any())
        obs.append(dict(f=int(r[j]),baseline=int(r[base]),active=bool(len(x)),proxy_error=int(dis[h]),
             delta_y=nice(p[j]-a['proxy'][j,4]),observed_mm=nice(a['w'][j]),enter_mm=nice(a['w'][h])))
    k=a['arm_valid']&(r>=0)&(dis<0)
    endpoint=m&(r>=0)&(r<=2)
    predmotion=out[:,2:5]
    e=np.linalg.norm(predmotion[k]-a['target'][k,:3],axis=1)
    drift=np.linalg.norm(stops['fixed10'][endpoint,2:5],axis=1)
    return dict(n=n,counts=dict(cnt),arm_mae_mm=nice(e.mean()),drift_mm=nice(drift.mean()),drift_p95=nice(np.percentile(drift,95)),
        bias=nice(np.mean(off)),median=nice(np.median(off)),mae=nice(np.mean(np.abs(off))),parent_mae=nice(np.mean(np.abs(b0))),
        exit_mae=nice(np.mean(np.abs(passes))),early_shortfall_mm=nice(np.mean(left)),rows=obs)
def rank(v):
    c=v['counts']
    # Prioritize avoiding spurious release on partial pulls and mistaking a closed grip for handoff.
    score=(19*c['early']+16*c['short_by15']+12*c['late']+6*c['empty_early']+
           20*c['exit_before_response']+4*c['exit_late']+
           sum(15*c[k+'_wrong_partial']+9*(c[k+'_tested']-c[k+'_can_release'])+25*c[k+'_premature_exit'] for k in ('fixed10','fixed14'))+
           1.3*(v['n']-c['narrow_at_release'])+3*v['mae']+2*v['exit_mae']+
           v['early_shortfall_mm']+v['arm_mae_mm']+2*v['drift_mm'])
    return nice(score)
def judge(model,a):
    out=output(model,a)
    def alt(w):return output(model,a,stress(a,w),np.full(len(out),w,'f'))
    vals=scores(a,out,{'fixed10':alt(10.),'fixed14':alt(14.)},alt(2.5))
    vals['score']=rank(vals)
    return vals
def main():
    init()
    a=data('val')
    board={}
    for name,mode,slow in RUNS:
        for s in STEPS:
            key=f'{name}_{s:04d}'
            v=judge(readnet(key),a)
            board[key]=v
    ranklist=sorted(board,key=lambda k:(board[k]['score'],k))
    save('validation',dict(order=ranklist,scores=board))
    for k in ranklist:
        v=board[k];c=v['counts']
        print(k,v['score'],v['mae'],v['exit_mae'],[r['f']for r in v['rows']],c['fixed10_can_release'],c['fixed10_wrong_partial'],c['empty_early'],c['short_by15'],v['drift_mm'],flush=True)
    print('PASS')
if __name__=='__main__':main()