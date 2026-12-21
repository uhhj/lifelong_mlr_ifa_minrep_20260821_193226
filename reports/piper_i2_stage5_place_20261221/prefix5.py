"""Recompute the four-stage prefix on held-out episodes, in order, using frozen windows."""
from observed5 import *
from geometry5 import vis_input,flow_input
@torch.inference_mode()
def build(sp):
    init();state()
    assert sp=='val' or (sp=='test' and (D/'choice.json').exists())
    m=Handoff(cfg)
    a=banks();src=demo(sp);tab=np.load(I/'windows.npz');win=tab['I2_'+sp]
    images=a['images'];k0=len(images);j=array(src['idx'])
    extra=np.load(C/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
    q=np.concatenate([a['state'],tab['I2_extra']])
    y=[];cp=unpack(J/'compression.pt')
    assert np.array_equal(win[:,-1],j)
    for i,ix in enumerate(phase_episodes(array(src['ep']))):
        m.reset_history()
        rows=[]
        for k in ix:
            ids=win[k]
            frames=np.stack([images[n]if n<k0 else extra[n-k0] for n in ids]).transpose(0,1,3,4,2).copy()
            ts=[int(a['stamps_ns'][n])if n<k0 else int(a['stamps_ns'][j[k]])-(7-h)*33333333 for h,n in enumerate(ids)]
            obs=q[ids].tolist()
            seq=[(int(n),int(n))for n in ids]
            p=m.predict_window(frames,dict(state_rows=obs,q=obs[-1],execution=1,mode_at_query='execute'),ts,seq)
            tr=m.trace
            assert tr['ready']and not tr['missing_state_indices']
            x=m.first._input()[0][0].cpu()
            proj=flow_input(x,cp)[0]
            rows.append(dict(p=p,phase=tr['m6_stage'],jaw=tr['jaw_logits'],jointview=tr['pick4_active'],
                blend=tr.get('pick4_blend',0.),arm=tr['arm_model'],core=tr.get('pick4_parent_target',p[:6]),
                core_goal=tr['pick4_parent_goal'],visual=np.r_[proj,vis_input(frames[-1,1])],pose=obs[-1]))
        w=np.array([r['p'][6] for r in rows])
        emit(sp,i,len(rows),[(int(j[ix[b]]-j[ix[0]]),int(w[b])) for b in np.flatnonzero(np.diff(w)!=0)+1][:13])
        y.extend(rows)
    u={k:np.stack([r[k]for r in y])for k in y[0]}
    u.update(j=j,ep=array(src['ep']))
    name='prefix_'+sp
    f=D/(name+'.npz');np.savez(f,**u)
    out(name,dict(n=len(j),source=get('audit')['groups'][sp]['demo'],private=sha(f),state=state()))
    emit('PASS',len(j))
def prefix(sp):
    p=D/('prefix_'+sp+'.npz')
    assert sha(p)==get('prefix_'+sp)['private']
    return dict(np.load(p,allow_pickle=False))
if __name__=='__main__':build(sys.argv[1])
