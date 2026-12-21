"""Validate the final learned options with their own decision-time aperture and no future inputs."""
from selection import *
from second import EXTRA
def criteria(net,a):
    static=output(net,a)
    orig=a['w'].copy()
    idx=np.arange(len(orig))
    for v in phase_episodes(a['ep']):
        seen=v[a['hold'][v]]
        suggest=seen[static[seen,0]>0]
        j=suggest[0]if len(suggest) else seen[-1]
        orig[v]=a['w'][j]
    out=output(net,a,origin=orig)
    assert (out[:,0]==static[:,0]).all()
    def alt(w):return output(net,a,stress(a,w),np.full(len(out),w,'f'))
    u,v=alt(10.),alt(14.)
    vs=scores(a,out,{'fixed10':u,'fixed14':v},alt(2.5))
    stopped=a['mask']&a['hold']&(a['rel']>=0)&(a['rel']<=3)
    miss=alt(4.)
    ghosts=slipped=0;checks=0
    for ids in phase_episodes(a['ep']):
        i=ids[a['hold'][ids]&(a['rel'][ids]<=0)&a['mask'][ids]]
        ghosts+=int((miss[i,0]>0).any())
        j=i[a['progress'][i]<(a['proxy'][i,4]-24.)]
        if len(j):
            checks+=1
            slipped+=int((miss[j,0]>0).any())
    vs['empty4']=ghosts;vs['early4']=slipped;vs['early_trials']=checks
    vs['score']=nice(rank(vs)+5*ghosts+8*slipped+5*vs['drift_p95'])
    return vs
@torch.no_grad()
def main():
    init()
    assert not (D/'lock.json').exists()
    a=data('val');board={}
    for name,mode,slow in RUNS+EXTRA:
        for step in STEPS:
            key=f'{name}_{step:04d}'
            board[key]=criteria(readnet(key),a)
    ranklist=sorted(board,key=lambda k:(board[k]['score'],k))
    save('selection',dict(order=ranklist,scores=board))
    for k in ranklist[:12]:
        v=board[k];c=v['counts']
        print(k,v['score'],v['mae'],v['exit_mae'],[r['f']for r in v['rows']],c['fixed10_can_release'],c['fixed10_wrong_partial'],c['empty_early'],v['empty4'],c['short_by15'],v['drift_mm'])
    print('PASS')
if __name__=='__main__':main()