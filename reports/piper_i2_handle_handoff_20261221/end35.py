"""Reproduce the final comparison, including ordinary and promoted releases, from offline evidence."""
from final35 import *
from motion35 import judge_motion
def collect():
    v=check()
    spec=read(D/'motion_lock.json')
    tests=read(D/'motion_test.json')
    teacher=chosen('pair');net=chosen('motion')
    a=data('test')
    assert tests['parent']==judge_motion(a,teacher,teacher)
    assert tests['candidate']==judge_motion(a,net,teacher)
    board=read(D/'motion_board.json')['scores']
    k=min(board,key=lambda q:board[q]['val']['cost'])
    assert k==spec['model']and k!='pair'
    assert board[k]['val']==judge_motion(data('val'),net,teacher)
    assert spec['parent']==v['weights']and spec['sha']==board[k]['sha']
    for split in ('train','val','test'):
        a=data(split)
        assert np.array_equal(output(teacher,a)[:,:2],output(net,a)[:,:2])
    ret=read(D/'motion_retention.json')
    assert ret==read(D/'pair_retention.json')
    cases=read(D/'motion_response.json')
    assert cases['model']==spec['sha']
    assert len(cases['experiments'])==6
    for q in cases['experiments']:
        assert q['prefix']==0. and q['early_pick']==0 and q['prior_grasp_count']==0
        if q['feedback']=='unchanged':assert q['to_pick']is None
        else:assert q['first_change']<q['to_pick']<q['over_50']
    values=read(D/'motion_field.json')
    assert values['locked']==spec['sha']
    for i,(old,new)in enumerate(zip(v['field'],values['trials'])):
        p=D/f'motion_{i}.npz';assert sha(p)==new['private_digest']
        z=dict(np.load(p));b=dict(np.load(D/f'both_{i}.npz'))
        assert old['image_hash']==new['input_hash']and np.array_equal(z['candidate'][:,6],b['candidate'][:,6])
        assert old['new']==new['new'] and old['dispatch']==dispatch(z,i)
        assert new['prefix_max']==0. and new['exact_prefix']==new['prefix']
        sel=(z['mode']=='release')|(z['mode']=='opening')
        assert np.array_equal(z['candidate'][~sel],b['candidate'][~sel])
        def stats(t,mask):
            if not mask.any():return None
            u=pose(t[mask,:6])-pose(z['q'][mask,:6])
            return dict(mean=np.mean(np.linalg.norm(u[:,:3],axis=1)),abs95=np.percentile(np.abs(u[:,:3]),95,axis=0),
                median=np.median(np.linalg.norm(u[:,:3],axis=1)),n=len(u))
        full=np.flatnonzero(z['active']&z['prev'])
        overlap=abs(z['candidate'][full,:6]-z['base'][full,:6]).max() if len(full) else None
        old.update(prior_branch_prefix=old['prefix'],prefix=new['prefix'],byte_equal_head_count=new['exact_prefix'],
              transfer=new['transfers'],after_pick=z['dt'][np.where(z['active'])[0][0]]if z['active'].any()else None,
              overlap_rad=overlap,intersection=len(full),
              base_motion=stats(z['base'],sel),first_motion=stats(b['candidate'],sel),predicted_motion=stats(z['candidate'],sel),
              old_pick_at_mm=float(z['obs'][np.where(z['prev'])[0][0]])if z['prev'].any()else None)
        if i==3:
            k=z['candidate'][:,:6]!=z['base'][:,:6]
            u=np.flatnonzero(k.any(1))
            assert np.array_equal(u,np.arange(213,230)) and np.array_equal(z['candidate'][230:],z['base'][230:])
    v.update(intent=v['chosen'],intent_sha=v['weights'],chosen=spec['model'],weights=spec['sha'],bytes=(D/(spec['model']+'.pt')).stat().st_size,
        validation_sha=spec['validation'],test_motion=tests,installed=False,utc=stamp())
    assert v['verified']['station']==station()
    return v
@torch.inference_mode()
def main():
    init();torch.set_num_threads(1)
    v=collect()
    if '--verify'in sys.argv:
        a=read(D/'result.json')
        assert a.pop('utc')and v.pop('utc')
        assert json.loads(json.dumps(v,default=js))==a
        assert read(D/'candidate.json')['source']==sha(D/'result.json')
    else:
        assert not (D/'result.json').exists()
        if (D/'candidate.json').exists():save('intent_candidate',read(D/'candidate.json'))
        save('result',v)
        save('candidate',dict(utc=v['utc'],frozen=v['verified'],weights=v['weights'],file=v['chosen']+'.pt',source=sha(D/'result.json'),
          purpose='Offline I2 handle release and handoff',installed=False,intent=v['intent'],natural=True,
          adapter='offline_adapter.Replay(model, chosen("motion"), natural=True)',status='offline_only',
          open_issue='Unexplained first-session opening and absent per-client serial transcript.'))
    print('PASS',v['windows'],v['weights'],flush=True)
if __name__=='__main__':main()