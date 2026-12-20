"""Private offline training and evaluation. Reads frozen I2 studies and writes only to this run."""
from pathlib import Path
import sys
DEST=Path(__file__).resolve().parent
FROZEN_DIR=DEST.parent/'i2_contact_rail_20261220'
sys.path.insert(0,str(FROZEN_DIR))
import contact_bank as frozen_examples
assert Path(frozen_examples.__file__).parent==FROZEN_DIR
import lineage as archive
from lineage import *
from intermediate import extend,calibrated,change
extend()
sys.path[:0]=[str(DEST),str(FROZEN_DIR)]
BASE_SHA='eefe50258075ce058e58ccdf6c5c9aca25926810ff5f5f56dc1ffe5581001b57'
BASE_PT=FROZEN_DIR/'aligned_offline.pt'
def result(n): return read(DEST/(n+'.json'))
def write(n,obj):
    path=DEST/(n+'.json')
    assert path.parent==DEST
    s=path.with_suffix('.json.tmp')
    s.write_text(json.dumps(obj,allow_nan=False,indent=1,default=lambda o:o.tolist())+'\n')
    s.replace(path)
def store_pt(n,obj):
    p=DEST/(n+'.pt')
    assert p.parent==DEST
    tmp=p.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(p)
def verify():
    return archive.clean() and sha(BASE_PT)==BASE_SHA and val('station_private')==result('station_before_private')
def begin(cuda=True):
    archive.prep(cuda)
    assert verify()
    a=val('aligned_bundle')
    assert a['weight']==BASE_SHA and a['step']==1800 and a['jaw']==JAW_HASH
    assert a['adapter']==sha(FROZEN_DIR/'offline_adapter.py')
    assert all(sha(FROZEN_DIR/n)==v for n,v in val('public_summary/provenance')['code'].items())
    if cuda:
        torch.set_num_threads(3)
        torch.cuda.set_per_process_memory_fraction(.78)
def source_model(device='cuda'):
    net=archive.model(device)
    d=load(BASE_PT)
    meta=d['specialization']
    assert meta['base']==DIGEST and meta['updates']==1800 and meta['name']=='aligned'
    assert meta['axis']=='aligned' and meta['jaw']==JAW_HASH
    assert d['parent']==inc.PARENT and d['prompt']==inc.PROMPT and np.array_equal(d['action_units'],U)
    net.load_state_dict(d['decoder'],strict=True)
    return net.eval().requires_grad_(False)
def indices():
    begin(False)
    a=val('ledger')
    assert a['jaw_epoch']==13 and a['targets']==[5,30,55] and a['seconds']==30
    assert sha(BASE/'windows.npz')==read(BASE/'index.json')['index_sha']
    assert sha(BASE/'epoch015.pt')==FROZEN and sha(inc.ROOT/'ep009.pt')==inc.PARENT
    sources=set(a['historical']['train'])
    valid=set(a['historical']['val'])
    evals=set(i[1] for i in SOURCES)
    assert len(evals)==6 and not (sources&valid or (sources|valid)&evals)
    seen=set()
    rows={}
    for sp in ['train','val','test']:
        x,z=natural(sp)
        r=a['split'][sp]
        assert x['ids'].shape==(r['windows'],8) and len(set(x['group']))==r['episodes']
        assert sig(x['ids'])==r['sha'] and torch.isfinite(z['z']).all() and np.isfinite(x['q']).all()
        frames=set(x['ids'].ravel().tolist())
        assert not seen&frames
        seen|=frames
        rows[sp]={k:r[k] for k in ['episodes','windows','sha','valid_motion','masked']}
    net=source_model('cpu')
    assert not any(p.requires_grad for p in net.parameters())
    assert sha(FROZEN_DIR/'aligned_best.pt')==val('aligned_bundle')['head']
    head=load(FROZEN_DIR/'aligned_best.pt')['model']
    assert all(torch.equal(head[k],p) for k,p in net.policy_head.state_dict().items())
    assert len(result('station_before_private'))==197
    assert verify()
    facts=dict(split=rows,base=BASE_SHA,head=val('aligned_bundle')['head'],jaw=JAW_HASH,jaw_epoch=13,
        parent=inc.PARENT,episode_counts=[len(sources),len(valid),len(evals)],steps=1800,targets_mm=a['targets'],
        console_files=197,original_ledger=sha(FROZEN_DIR/'ledger.json'),intact=True,
        duration_s=30,transport=P['gripper_transport'],archive=a['archive'],at=clock())
    write('indices',facts)
    print('PASS',rows)
if __name__=='__main__':indices()
