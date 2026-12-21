"""Aggregate replay checks. All final results reference the frozen parent model files."""
from field import *
from optical import fit
from front41 import first,pose
def views():
 h={}
 for k in ['train','val','test']:
    a,v,x=first(k)
    tag=c.get('verified_'+k)
    assert len(a['e'])==tag['windows'] and len(a['edges'])==tag['episodes']
    h[k]=dict(episodes=tag['episodes'],windows=tag['windows'],index_hash=tag['index_hash'])
 return h
def check_proxy():
 x={}
 for sp in ['val','test']:
    j,key=fit(sp)
    for i in (5,6):
        b=trace(i)
        tail=b['t']>b['t'][-1]-5
        d=c.priv(i)
        rows=[r for r in map(json.loads,d.open()) if r.get('sent')]
        xyz=pose(b['q'][tail,:6])
        v=[]
        from eyes41 import points
        for n in np.flatnonzero(tail):
            img=cv2.cvtColor(cv2.imread(str(d.with_suffix('')/rows[n]['images']['model'])),cv2.COLOR_BGR2RGB)
            v.append(points(np.stack(np.hsplit(img,2)))[:3])
        direction=key-np.stack(v)
        for name,tag in [('A','A'),('B','Full'),('C','Visual')]:
            sent=np.load(D/(tag+str(i)+'.npz'))['sent']
            step=pose(sent[tail,:6])-xyz
            slope=np.sum((step@j)*direction,1)/np.linalg.norm(direction,axis=1)
            x[sp+str(i)+name]=dict(median=np.median(slope),positive=int(sum(slope>0)),n=len(slope))
 return x
def seal():
 init()
 assert cfg['sync']['package']==c.get('sync_manifest')['private_bundle']
 assert all(c.sha(W/cfg[k]['path'])==cfg[k]['sha256']for k in ['approach','quiet','handoff','sync','retain_step','jaw_step'])
 assert c.sha(W/cfg['checkpoint'])==cfg['sha256']
 assert c.sha(S/'profiles.json')==c.read(D.parent/'i2_sync60_console_20261221/audit.json')['after']
 hashes={p.name:c.sha(p) for p in D.glob('*.py') if p.name not in ('probe.py','debug.py')}
 # Confirm field source hashes and the controller projection against every captured send.
 ok=[]
 for i in range(1,8):
    b=trace(i);p,r=dispatch(b,b['raw'],True)
    assert r['ok'] and np.max(abs(p-b['sent']))<2e-6
    assert c.read(D/('Full%d.json'%i))['hash']==c.read(D/('B%d.json'%i))['hash']
    ok.append(dict(n=len(p),action_error=float(np.max(abs(p-b['sent']))),
        sources=[c.sha(v) for v in [c.priv(i),c.priv(i).with_suffix('')/'inputs.jsonl']]))
 return dict(sources=hashes,input=ok,splits=views(),independent_proxy=check_proxy(),
     config=[cfg['gripper_transport'],cfg['gripper_close_mm'],cfg['field_m6']['cube_mm'],cfg['gripper_open_mm'],cfg['duration']],
     bundle=cfg['sync']['package'],registry=c.sha(S/'profiles.json'),trained=[c.read(D/(k+'.json'))for k in ['training','training2']])
if __name__=='__main__':write('manifest',seal())
