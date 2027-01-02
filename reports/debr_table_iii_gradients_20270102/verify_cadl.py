"""Check the original CADL identity against available checkpoints, without training.

Historical stage 6, 7 and 8 files were serialized from an ordered five-field
dictionary to a binary stream. The later run used extra input bindings and a
different experiment contract. Build the historical *representation* of the
available state in RAM only. Accept identity only when the entire byte digest
equals the one recorded by the historical experiment. Never use metric parity
as a substitute. Stage 9 also contains optimizer, RNG and training history, so
this test does not establish final checkpoint identity.
"""
from pathlib import Path
import torch, json, hashlib, io, sys
torch.set_num_threads(1)
def js(p):
    return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def stream_sha(obj):
    with io.BytesIO() as f:
        torch.save(obj,f)
        return hashlib.sha256(f.getbuffer()).hexdigest()
def sd_signature(sd):
    h=hashlib.sha256()
    for k,v in sorted(sd.items()):
        assert k.startswith('module.')
        h.update(k[7:].encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def verify(target):
    root=Path('debr_ra_align_exec_1226')
    base=Path('debr_align_1224')
    for q,proof in sorted(target.items()):
        d=root/'cases'/(q+'_RA')
        cpu=js(d/'FINAL_CPU.json')
        assert cpu['status']=='PASS_CPU_CASE_RECONSTRUCTION'
        assert sha(d/'LOCK.json')==cpu['contract']
        lock=js(d/'LOCK.json')
        log=js(d/'EPOCHS_A.json')
        audit=js(base/'shared'/q/'INPUT_AUDIT.json')
        for t in range(6,10):
            k=str(t)
            prev=proof[k]
            p=root/'models'/(q+'_RA')/('stage%d.pth'%t)
            ck=cpu['checkpoints'][k]['sha256']
            assert sha(p)==ck
            pos='manifests/task%d.json'%t
            assert sha(d/pos)==lock[pos]
            rows=js(d/pos)['rows']
            assert prev['sampler0']==log[(t-6)*100]['sampler_sha256']
            test=dict(id=q,stage=t,available=ck,archived=prev['sha256'],
                      order_hash=prev['sampler0'],new_total=audit[k]['total'],
                      new_exact=audit[k]['historical_file_sha_matches'],
                      valid=audit[k]['valid'],label_matches=audit[k]['label_sha_matches'],
                      source_manifest=lock[pos])
            assert test['valid']==test['label_matches']
            if t>6:
                old=[[i,r['task'],r['sha256']]for i,r in enumerate(rows) if r['task']<t and r['bc_valid']]
                scale=js(d/('EXEC_SCALE_A_%d.json'%t))['scale']
                test.update(old_count=len(old),old_exact=digest(old)==prev['old_order'],
                            old_digest=digest(old),scale_exact=digest(scale)==prev['scale'])
                assert len(old)==prev['old_size']
            if t<9:
                data=torch.load(p,map_location='cpu')
                assert data['stage']==t and data['epoch']==99 and data['steps']==prev['steps']
                assert data['contract']==cpu['contract'] and len(data['state_dict'])==100
                # Verify local deterministic stream serialization on the original bytes first.
                assert stream_sha(data)==ck
                state=data['state_dict']
                old=dict(state_dict=state,stage=t,epoch=99,steps=prev['steps'],contract=prev['contract'])
                candidate=stream_sha(old)
                test.update(serialized=candidate,match=candidate==prev['sha256'],
                            state=sd_signature(state))
                del state,old,data
            print(json.dumps(test,sort_keys=True,separators=(',',':')),flush=True)

if __name__=='__main__':
    if 'target' not in globals():
        target=js(Path(sys.argv[1]))
    verify(target)
