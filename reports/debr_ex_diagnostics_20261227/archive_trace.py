"""Compute trace digests for comparison against the archival C arm. No raw tensors exported."""
from pathlib import Path
import json,hashlib
def read(p):
    return json.loads(p.read_bytes())
def digest(x):
    x=json.dumps(x,sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(x).hexdigest()
def reduce_case(d,current):
    arm='A' if current else 'C'
    start=read(d/f'INITIAL_{arm}.json')
    epochs=read(d/f'EPOCHS_{arm}.json')
    rows=sorted([r for r in read(d/'OUTCOMES.json') if r['arm']==arm],key=lambda v:(v['stage'],v['task'],v['initial_index']))
    assert len(epochs)==400 and len(rows)==200
    result=dict(device=start['hardware']['device'],versions={k:start['hardware'][k]for k in ('torch_version','cuda_version','cudnn_version','matmul_tf32','cudnn_tf32')},initial=digest(start['tensors']),rng_digest=digest(start['rng']),pre=start['official_cp_sha256'])
    keys=['stage','task','initial_index','env_seed','initial_sha256','initial_file_sha256','noise_sha256']
    result['pairs']=digest([[r[k] for k in keys] for r in rows])
    result['stage_action']=[digest([r['action_stream_sha256'] for r in rows if r['stage']==t]) for t in range(6,10)]
    result['trajectory_bits']=''.join(str(int(r['success'])) for r in rows)
    result['order']=digest([[r[k] for k in ('stage','epoch','batches','sampler_sha256','lr_first','lr_after')] for r in epochs])
    result['counts']=digest([[int(r['totals'][k]) for k in ('valid','invalid','old_eligible')] for r in epochs])
    result['loss_signatures']=[]
    for r in epochs:
        v=r['totals']
        losses=[v['loss'],v['bc'],v['ifa'],v.get('expert_loss',v.get('exec_loss')),v.get('expert_route',v.get('route_loss'))]
        result['loss_signatures'].append(digest([float(val) for val in losses])[:24])
    result['scales']=[]
    result['replay']=[]
    for t in (7,8,9):
        if current:
            scale=read(d/f'EXEC_SCALE_A_{t}.json')['scale']
            mask=read(d/'manifests'/f'task{t}.json')['rows']
            ident=[[i,r['task'],r['sha256']] for i,r in enumerate(mask) if r['task']<t and r['bc_valid']]
        else:
            meta=read(d/f'TEACHER_C_{t}.json')
            scale=meta['scales']
            ident=[[r['index'],r['task'],r['sample_sha256']] for r in meta['rows']]
        result['scales'].append(digest(scale))
        result['replay'].append(digest(ident))
    return result
if __name__=='__main__':
    for d in sorted(Path('debr_ra_align_exec_1226/cases').glob('*_RA')):
        print(json.dumps(dict(case=d.name[:-3],**reduce_case(d,True))),flush=True)

