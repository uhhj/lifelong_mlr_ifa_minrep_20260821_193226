"""Private observations for paired replay only. They are inaccessible to the fitting loader."""
from p4 import *
from vision4 import *
from functools import lru_cache
from settle_predictor import SettleHeld
RECORDS=[
 [
  "20261221_125006",
  "7fb3044da7ae28079a8287997917102edf65b50ca873067e2456f56dbfe57029",
  "58356a5c6a05e18e6166c512ceff2b34b37273b305b6aeadb80ee4cf9529cb41",
  598,
  "2782accc7c7e4cb14bbcb2ac0cb0c8e4fe09a2b318b56f9adeb3d5a562467a5f"
 ],
 [
  "20261221_125412",
  "595890eef1fa247ff8f2c2e322eb8144f4b68f87196e9baf102fc65a36ad8eb9",
  "aed5654f0a887c23ff3e0d3a3a3df3624106d759b11695468469d78568406c91",
  843,
  "55e5274170d8df29609993e7096a36edbb7275bd3715dcde91d7a427cb703398"
 ],
 [
  "20261221_125531",
  "820bd90264a268f36ff9ffdbc1d4ec1262c4d45d63fa5de40dcbf1ac77540175",
  "84342b56ea07d5e87fa935359c2fcaeb67110b04f9c3b293f2eed286bff4ce4c",
  658,
  "6d0cb32f8e6b090c0f07e399ec7d2b08dfacb6ca54cdfd659503779bea2e3c0d"
 ],
 [
  "20261221_125656",
  "e05e8ec04f8ba593e484f6d27bb7814b2209087cc0d5bdf21a09f509f406781d",
  "fdf0eedcbf601ee1f711c57eca307b2e0ec9b0e4a2767cbd2c876e5ae7f103fb",
  395,
  "38a1b38a1b1e008f0947a48ad88a18bc15eb7e242081cd56fa7d8ba9ec5ae5db"
 ],
 [
  "20261221_125826",
  "6dbf3c4d711455bc151e3281e82d5dde44557e720f51c2e0404d410a31b225c0",
  "db18538fce33ec0a70ef8084939108befa7ae21447b829e8d1609edc4d634cb9",
  876,
  "d8d92e609c8c915fe405fb8029547c1a751ba96dc3ea5a143d750204dbeba39c"
 ],
 [
  "20261217_205040",
  "2ad79024a0e189dcd604eb7c84004b834d960a9f37aa7403551f533c2de1b9d3",
  "c20cf143ba1eb5b81df1cf27253649ddb4e46874a2bc35de372144be9dcffd89",
  704,
  "5cf315bef8a42748f299155f7653b50656440af7b3ef38d0a9cf966f7eaaef48"
 ]
]
def path(i):
    name=RECORDS[i][0]
    p,=R.glob(name+'_*I2-*.jsonl')
    return p
def lines(p):return [json.loads(v)for v in p.open('rb')if v.strip()]
@lru_cache(maxsize=64)
def image(p):
    z=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
    assert z.shape==(144,384,3)
    return np.stack(np.hsplit(z,2))
def scan_record(i):
    rec=RECORDS[i]
    p=path(i);folder=p.with_suffix('');idx=folder/'inputs.jsonl'
    assert sha(p)==rec[1]and sha(idx)==rec[2]
    loglines=lines(p);start=next(z for z in loglines if z['event']=='start')
    if i<5:assert loglines[0]['policy']==profile
    sent=[r for r in loglines if r.get('sent')]
    by={u['stamp']:u for u in lines(idx)if u.get('mode_at_query')=='execute'}
    assert len(sent)==rec[3]
    for j,msg in enumerate(sent):
        row=by[msg['stamp']]
        images=np.stack([image(folder/w['images']['model'])for w in row['window']])
        ids=[tuple(u['cameras'][r]['sequence']for r in ('external','wrist'))for u in row['window']]
        assert len(ids)==8 and np.all(np.diff(ids,axis=0)==1)
        req=dict(q=row['q'],state_rows=row['plan']['state_rows'],execution=1,mode_at_query='execute')
        yield start,(images,req,row['history'],ids),msg,row
@torch.inference_mode()
def archive():
    seed(4142);meta=audit()
    assert meta['station_digest']==readj('audit')['station_digest']
    norm=dict(np.load(W/profile['cube_m3']['path']/'norm.npz'))
    m=SettleHeld(profile)
    results=[]
    with torch.jit.optimized_execution(False):
        for i,rec in enumerate(RECORDS):
            m.reset_history()
            t=time.time();vis=hashlib.sha256()
            a={}
            for j,(start,args,y,row)in enumerate(scan_record(i)):
                if j==0:
                    t0=last_time=start['mono_ns'];previous=start['initial']
                    uv=goal_uv(args[0][:,0],norm)
                before=m.first.memory[0].detach().cpu().clone()
                pred=m.predict_window(*args)
                tr=m.trace
                assert tr['ready']and not tr['missing_state_indices']
                if i<5:
                    assert np.array_equal(pred,y['p'])and np.array_equal(row['plan']['jaw_logits'],tr['jaw_logits'])
                    assert y['sent'][6]==pred[6]
                vis.update(args[0].tobytes())
                x,f,tm,state=m.first._input()
                u,v=args[0][-1]
                item=dict(ep=0,x=x[0],f=f[0],t=tm[0],before=before,code=int(state[0,0]),route=tr['m6_stage'],raw=tr['jaw_logits'],axes=pred[:6],
                        hand=wrist(v),top=current_target(u,uv,norm),idx=j,valid=True,stamp=y['stamp'],dt=(y['mono_ns']-last_time)*1.e-9,
                        q=y['q'],meas=y['measured_at_send'],recorded=y['sent'],previous=previous,
                        seconds=(y['mono_ns']-t0)*1.e-9,current=y['gripper_at_image']['current_ma'])
                for k,z in item.items():
                    if torch.is_tensor(z):value=z.detach().cpu().clone()
                    elif isinstance(z,(int,bool)):value=torch.tensor(z)
                    else:value=torch.as_tensor(z,dtype=torch.float64)
                    a.setdefault(k,[]).append(value)
                previous=y['sent'];last_time=y['mono_ns']
            assert vis.hexdigest()==rec[4]and j+1==rec[3]
            a={k:torch.stack(v).contiguous()for k,v in a.items()}
            assert torch.isfinite(a['x']).all()
            h=pack('record%d'%i,a)
            out=dict(episode=i+1,n=j+1,sha=h,images=vis.hexdigest(),source=rec[1],match=(j+1 if i<5 else None))
            results.append(out)
            log('verified record',i+1,j+1,round(time.time()-t,1))
    assert scan()=={**read(M/'before.json'),**read(M/'installed.json')['changed']}
    save('records',dict(records=results,peak_mib=torch.cuda.max_memory_reserved()//2**20))
    log('PASS')
if __name__=='__main__':archive()
