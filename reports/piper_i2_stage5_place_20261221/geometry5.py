"""Condition the place prior on the opening seen by the frozen policy.
Training uses only the previous 50 successful training examples. All observations are causal."""
from stage5 import *
from handoff_predictor import array as as_array
from jointview_predictor import semantic
def context(frame,hand):
    # Differentiable center of the positive gradients on the left part of the drawer.
    # The input is the existing 192 x 144 RGB image, sampled when closing on the cube.
    p=frame[14:54,79:91].astype('f').reshape(40,3,4,3).mean((2,3))
    d=p[:-2]-p[2:]
    def weighted(x,a):
        f=np.exp((x-x.max(0))/10.)
        return (np.arange(a,a+len(x))[:,None]*f).sum(0)/f.sum(0)
    gap=weighted(d[11:36],11)-weighted(d[1:10],1)
    return np.r_[hand[:3],np.median(gap),gap].astype(float)
def contexts(sp):
    a=banks();x=[];y=[]
    for z in items(sp):
        _,o,p,l,_=edges(a,z)
        hand=fk(np.asarray(a['state'][o,:6],float))[0]
        x.append(context(a['images'][p,0].transpose(1,2,0),hand))
        y.append(pose(a['state'][l:l+1,:6])[0])
    return np.array(x),np.stack(y)
def fit(x,y,mode,reg):
    cols={'global':[],'arm':[1],'top':[3],'pair':[1,3],'full':[0,1,2,4,5,6]}[mode]
    u=x[:,cols];m=u.mean(0);s=np.sqrt(u.var(0)+1)
    v=(u-m)/s
    # Robust center on axes that depend weakly on drawer extension.
    mid=np.median(y,0)
    w=np.linalg.solve(v.T@v+np.eye(len(cols))*reg,v.T@(y-mid))
    w[:,[0,2,3,4,5]]=0.
    return dict(cols=cols,mu=m,sig=s,beta=w.reshape(len(cols),6),bias=mid,mode=mode,ridge=reg)
def predict(cp,x):
    n=len(cp['cols'])
    return np.array(cp['bias'])+((np.asarray(x)[...,cp['cols']]-np.asarray(cp['mu']))/np.asarray(cp['sig']))@np.array(cp['beta']).reshape(n,6)
def center(sp,cp):
    x,y=contexts(sp)
    g=predict(cp,x)
    return dict(n=len(x),xerr=np.abs(y[:,0]-g[:,0]).mean(),yerr=np.abs(y[:,1]-g[:,1]).mean(),
           norm=np.mean(np.linalg.norm(g[:,:2]-y[:,:2],axis=1)),median=np.median(np.linalg.norm(g[:,:2]-y[:,:2],axis=1)),
           median_xyz=np.median(y[:,:3],axis=0),median_goal=np.median(g[:,:3],axis=0))
def derive():
    a,b=contexts('train')
    assert len(a)==50
    board=[]
    for tag in ['global','arm','top','pair','full']:
        for strength in ([5.] if tag=='global'else [1.,5.,12.,25.,50.]):
            yh=[]
            for i,x in enumerate(a):
                mask=np.arange(len(a))!=i
                yh.append(predict(fit(a[mask],b[mask],tag,strength),x))
            e=np.asarray(yh)-b
            board.append(dict(mode=tag,ridge=strength,mae=np.mean(abs(e[:,1])),xy=np.mean(np.linalg.norm(e[:,:2],axis=1))))
    board.sort(key=lambda r:r['mae'])
    win=board[0];emit('top',board[:3])
    return fit(a,b,win['mode'],win['ridge']),dict(board=board,arm_corr=np.corrcoef(a[:,1],b[:,1])[0,1],eye_corr=np.corrcoef(a[:,3],b[:,1])[0,1])
def vis_input(frame):
    # Compact color features from the wrist tip, drawer lip and the blue/pink tray edges.
    x=frame[16:144,16:176].astype('f').reshape(8,16,10,16,3).mean((1,3))
    r,g,b=x.transpose(2,0,1)
    return np.stack([(r+g+b)/3.,r-b],axis=0).reshape(-1)
def flow_input(x,cp):
    return ((semantic(x.reshape(-1,4158))-cp['mean'])/cp['scale']@cp['mat']).detach().cpu().numpy()
def make(sp):
    if sp=='test':assert (D/'choice.json').exists()
    src=demo(sp);a=banks()
    j=array(src['idx']);ep=array(src['ep']);time=array(src['stamp']).astype('int64')
    pos=pose(a['state'][:,:6]);q=array(src['x'])[:,-56:].reshape(-1,8,7).astype(float)
    assert np.max(np.abs(pos[j]-pose(q[:,-1,:6])))<.002
    q[:,:,6]*=1000.
    cp=unpack(J/'compression.pt')
    low=flow_input(src['x'],cp)
    pic=np.stack([vis_input(a['images'][k,1].transpose(1,2,0))for k in j])
    v=np.c_[low,pic]
    assert np.isfinite(v).all()
    cx=get('center')['fit']
    raw,labels=contexts(sp)
    goals=predict(cx,raw)
    x=[];stats=[]
    g=np.r_[0,np.cumsum(np.array(a['gap_after'],int))]
    invalid=np.r_[0,np.cumsum(~np.array(a['gripper_valid'],bool))]
    split=items(sp)
    for i,it in enumerate(phase_episodes(ep)):
        episode=split[i];h,o,p,l,r=edges(a,episode)
        intent=int(src['edges'][i,3]);end=episode['stop']
        assert p<intent<=l<r
        v0=np.arange(l,r)
        # Physical-width landmark is a label for supervision, never a runtime decision.
        clear=v0[(a['state'][v0,6]>=50)&(a['gripper_valid'][v0].astype(bool))]
        clear=int(clear[0]) if len(clear)else int(r)
        h0=j[it];u=h0+3
        valid=array(src['valid'])[it]&(h0>=p)&(u<end)
        valid &= (g[h0]==g[u])&(invalid[u+1]==invalid[h0])
        valid &= np.isfinite(q[it]).all((1,2))
        assert np.any(valid)
        keep=it[valid]
        x.append([int(h),int(o),int(p),int(intent),int(l),clear,int(r),int(end)])
        stats.append([len(keep),sum(j[keep]<intent),sum((j[keep]>=intent)&(j[keep]<clear)),sum((j[keep]>=clear)&(j[keep]<r)),sum(j[keep]>=r)])
    rings=np.array(x)
    target=j+3
    mask=(array(src['valid']).astype(bool))&(j>=rings[ep,2])&(target<rings[ep,7])
    mask &= (g[j]==g[target])&(invalid[target+1]==invalid[j])
    assert mask.sum()==sum(r[0]for r in stats)
    assert np.isfinite(pos[target[mask]]).all()and np.isfinite(q[mask]).all()
    phase=np.select([j<rings[ep,3],j<rings[ep,5],j<rings[ep,6]],[0,1,2],3)
    # This array is only a supervised target, not an observation.
    desired=pos[target]-pos[j]
    # Teach the wait interval on each demonstration until a physical opening is observed.
    desired[phase==1]=0.
    past=pose(q[:,[0,4,7],:6].reshape(-1,6)).reshape(-1,3,6)
    vals=dict(q=q,j=j,ep=ep,stamp=time,pos=pos[j],prev=past,valid=mask,teacher=desired,phase=phase,visual=v,
          base=pose(array(src['axes']))-pos[j],scores=array(src['raw']),code=array(src['code']),route=array(src['route']),
          goal=goals,reference=labels,landmarks=rings,ctx=raw)
    p=D/('place_'+sp+'.npz')
    np.savez(p,**vals)
    info=dict(source=get('audit')['groups'][sp]['demo'],private=sha(p),n=len(j),usable=int(mask.sum()),episodes=len(stats),
        stage_count=np.sum(stats,0)[1:],with_delay=int(np.sum(rings[:,5]-rings[:,4]>10)),unconfirmed=int(np.sum(rings[:,5]==rings[:,6])),
        anchors=center(sp,cx),valid_hash=digest(mask))
    out('place_'+sp,info)
    emit('bank',sp,info['usable'],info['stage_count'],info['anchors']['norm'])
def bank(sp):
    q=D/('place_'+sp+'.npz')
    assert sha(q)==get('place_'+sp)['private']
    return dict(np.load(q,allow_pickle=False))
def audit_pre():
    assert get('audit')['config']==state()['config'] and 'records'in get('stability')
    assert len(get('stability')['records'])==3
if __name__=='__main__':
    init();audit_pre()
    if len(sys.argv)>1:
        make(sys.argv[1])
    else:
        h,r=derive();out('center',dict(fit=h,**r))
        for sp in ('train','val'):make(sp)
