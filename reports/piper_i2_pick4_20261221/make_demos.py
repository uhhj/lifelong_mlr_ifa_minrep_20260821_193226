"""Index by the original MLR windows. Compute the original three-stage prediction once."""
from p4 import *
from vision4 import *
def teacher(b,sp):
    sys.path.insert(0,str(B))
    from verify_export import Restored
    from phase_run import chrono,moves
    src=B/('samples_'+sp+'.pt')
    assert sha(src)==read(src.with_suffix('.json'))['private']
    a=load(src)['geo_all']
    m=Restored().requires_grad_(False).eval()
    z=chrono(m,b,a)
    u=moves(b,z)
    assert len(b['ep'])==len(u)and torch.equal(z['code'],b['code'])
    return z,u
def prepare(sp):
    if sp=='test':assert (D/'selected.json').is_file()
    b=frozen(sp,sp=='test')
    if sp=='test':save('test_index',validate_split(sp,b))
    z,u=teacher(b,sp)
    j=array(b['j']);ep=array(b['ep'])
    norm=dict(np.load(W/profile['cube_m3']['path']/'norm.npz'))
    w=np.load(I/'windows.npz')['I2_'+sp]
    a=banks();im=a['images'];n=len(im)
    prefix=np.load(C/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
    ctx=np.empty((len(j),5),'f')
    wrist_info=np.empty((len(j),18),'f')
    plant=[]
    for i,idx in enumerate(phase_episodes(ep)):
        w0=w[idx[0]]
        uv=goal_uv([(im[k,0]if k<n else prefix[k-n,0]).transpose(1,2,0)for k in w0],norm)
        for k in idx:
            ctx[k]=current_target(im[j[k],0].transpose(1,2,0),uv,norm)
            wrist_info[k]=wrist(im[j[k],1].transpose(1,2,0))
        label=edges(a,items(sp)[i]);where=array(z['code'])[idx]
        switches=changes(where)
        plant.append(dict(i=i,n=len(idx),switches=where[switches].tolist(),
            early=int(sum((array(z['route'])[idx]==3)&(j[idx]<label[1]-10))),
            label=label,top=uv,eye=wrist_info[idx[np.argmin(abs(j[idx]-label[2]))],:6]))
    res=dict(idx=b['j'],ep=b['ep'],stamp=b['stamp'],x=b['x'],f=b['f'],t=b['t'],valid=b['valid'],edges=b['edges'],
         code=z['code'],route=z['route'],raw=z['raw'],axes=torch.from_numpy(u),before=z['before'],
         hand=torch.from_numpy(wrist_info),top=torch.from_numpy(ctx),flags=z['flags'])
    h=pack('demo_'+sp,res)
    a=dict(hash=h,n=len(j),episodes=len(plant),relative_codes=int((b['code']!=z['code']).sum()),early=sum(int(r['early']>0)for r in plant),
       observed=Counter(str(r['switches'])for r in plant),density=pct([r['eye']for r in plant]),top=pct([r['top']for r in plant]))
    save('demo_'+sp,a)
    log('PASS',sp,a)
if __name__=='__main__':
    seed(3881);assert audit()['station_digest']==readj('audit')['station_digest']
    for sp in sys.argv[1:]:prepare(sp)
