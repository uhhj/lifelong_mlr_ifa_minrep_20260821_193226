"""DEBR frozen-snapshot EX vs current-task BC gradient alignment.

Run in the private experiment parent, e.g. python -B diagnose.py auto full.
Only scalar statistics and identity hashes are emitted. Existing policies are
never updated. No optimizer, simulation, collection, or gradients on encoders.
"""
import os, sys, io, contextlib, hashlib, json, argparse, math, time, gc
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

BASE = Path('debr_align_1224')
SEL = ('Random', 'KCenter', 'RA')
EXROOT = dict(Random=Path('debr_random_align_exec_1226'),
              KCenter=Path('debr_kcenter_align_exec_1227'),
              RA=Path('debr_ra_align_exec_1226'))
SRC = BASE/'refs/GOAL_41/src'
LIB = EXROOT['RA']/'cases/GOAL_41_RA'
KEYS = [s+'_'+str(k) for k in (41,42,43) for s in ('OBJECT','GOAL')]
T0 = time.monotonic()
MARKER = 'EXRESULT '
GROUPS = ((0,3),(3,6),(6,7))
DEVICE = torch.device('cuda:0')
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.manual_seed(20270102)
torch.set_grad_enabled(True)


def emit(kind, **x):
    print(MARKER+json.dumps(dict(kind=kind, **x), allow_nan=False,
                            separators=(',',':'), ensure_ascii=True), flush=True)


def status(kind, **x):
    emit(kind, seconds=round(time.monotonic()-T0, 2), **x)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):
            h.update(data)
    return h.hexdigest()


def js(p, expected=None):
    if expected:
        assert sha(p)==expected, str(p)
    return json.loads(Path(p).read_bytes())


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def load(p, expected):
    assert sha(p)==expected, str(p)
    return torch.load(p,map_location='cpu')


def signature(sd):
    h=hashlib.sha256()
    for name, t in sorted(sd.items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def available():
    free,cap=torch.cuda.mem_get_info()
    if free < 5*1024**3:
        raise RuntimeError('Insufficient spare device memory')
    assert int(next(s.split()[1] for s in open('/proc/meminfo') if s.startswith('MemAvailable:'))) > 3700000


def setup():
    global expert, masked_bc, params, OfficialGPT2Decoder, GMMHead
    locks=js(LIB/'LOCK.json')
    for f in ('losses.py','legacy_losses.py'):
        assert sha(LIB/f)==locks[f]
    config=BASE/'config'
    assert (config/'config_adaptation.yaml').is_file()
    os.environ.update(LIBERO_CONFIG_PATH=str(config.resolve()),HF_HOME=str((BASE/'cache/huggingface').resolve()),
                      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MUJOCO_GL='egl',MPLBACKEND='Agg')
    sys.path.insert(0,str(SRC.resolve()))
    sys.path.insert(0,str(LIB.resolve()))
    with contextlib.redirect_stdout(io.StringIO()):
        from libero.lifelong.models.modules.transformer_modules import OfficialGPT2Decoder
        from libero.lifelong.models.policy_head import GMMHead
        from caet_v3_exp.model import masked_bc, params
        from losses import expert
    fps={p.name:sha(p) for p in (SRC/'libero/lifelong/models/brief.py',
         SRC/'libero/lifelong/models/policy_head.py',
         SRC/'libero/lifelong/models/modules/transformer_modules.py',
         SRC/'caet_v3_exp/model.py', LIB/'legacy_losses.py', LIB/'losses.py', LIB/'updates.py')}
    return fps


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal_transformer=OfficialGPT2Decoder(512,6,8,0.15,32,train=True)
        self.policy_head=GMMHead(512,7,num_modes=5,min_std=1e-4)

    def temporal_encode(self,x):
        b,t,m,e=x.shape
        assert (t,m,e)==(8,4,512)
        z=self.temporal_transformer(x.flatten(1,2))
        return z.view(b,t,m,e)[:,:,0,:]

    def new(self,x,y):
        h=self.temporal_encode(x)[:,-1]
        inp={'causal_bc_valid':torch.ones(len(y),device=y.device,dtype=torch.bool),
             'next_action':y}
        return masked_bc(self,h,inp,True)[0]

    def old(self,x,y,scale):
        assert not self.training
        return expert(params(self,x),y,scale)[0]


def rscale(y):
    return torch.stack([y[:,lo:hi].square().mean().sqrt().clamp_min(.1)
                        for lo,hi in GROUPS])


def get_case(key,sel,ex,files):
    root=EXROOT[sel] if ex else BASE
    tag=key+'_'+sel
    d=root/'cases'/tag
    cpu=js(d/'FINAL_CPU.json')
    assert cpu['case']==tag and cpu['status']=='PASS_CPU_CASE_RECONSTRUCTION'
    assert cpu['episodes']==200 and cpu['variant']=='ALIGN' and cpu['initial_states_and_paired_noise_exact']
    assert (d/'verify.exit').read_text().strip()=='0'
    lock=js(d/'LOCK.json',cpu['contract'])
    inp=js(d/'INPUT.json',lock['INPUT.json'])
    assert inp['selector']==sel and inp['variant']=='ALIGN' and bool(inp.get('execution_expert',False))==ex
    cfg=js(d/'resolved_random.json',lock['resolved_random.json'])
    assert cfg['policy']['policy_type']=='BriefPolicy' and cfg['train']['batch_size']==10
    assert cfg['policy']['policy_head']['network_kwargs']['low_eval_noise']==False
    assert cfg['policy']['policy_head']['loss_kwargs']['loss_coef']==1.
    if ex:
        assert inp['parent_control_lock_sha256']==sha(BASE/'cases'/tag/'LOCK.json')
        assert not cpu['stage6_tensor_deltas_vs_align']
        for f in ('legacy_losses.py','losses.py','updates.py'):
            assert files[f]==lock[f]==sha(d/f), (f,tag)
    epochs=js(d/'EPOCHS_A.json',cpu['light_sha256']['EPOCHS_A.json'])
    assert len(epochs)==400
    members={}
    for t in range(6,10):
        m='manifests/task%d.json'%t
        rows=js(d/m,lock[m])['rows']
        members[t]=rows
        assert len({(r['task'],r['sample']) for r in rows})==len(rows)
        assert all(r['task']<=t for r in rows)
        for ep in (0,99):
            q=epochs[(t-6)*100+ep]
            assert q['stage']==t and q['epoch']==ep
            ind=torch.randperm(len(rows),generator=torch.Generator().manual_seed(ep))
            assert hashlib.sha256(ind.numpy().astype(np.int64).tobytes()).hexdigest()==q['sampler_sha256']
    return dict(name=sel+('_EX' if ex else '_BC'), root=root,d=d,tag=tag,inp=inp,
                cpu=cpu,lock=lock,members=members)


def load_state(c,t):
    rec=c['cpu']['checkpoints'][str(t)]
    assert rec['strict_load'] and rec['finite']
    p=c['root']/'models'/c['tag']/('stage%d.pth'%t)
    cp=load(p,rec['sha256'])
    assert cp['stage']==t and cp['contract']==c['cpu']['contract']
    assert cp['manifest_sha256']==c['lock']['manifests/task%d.json'%t]
    sd={k[7:]:v for k,v in cp['state_dict'].items()
        if k.startswith(('module.temporal_transformer.','module.policy_head.'))}
    assert len(sd)==len(cp['state_dict'])==100
    assert all(not t.is_floating_point() or torch.isfinite(t).all() for t in sd.values())
    return sd


def case_data(key,files):
    available()
    cases={c['name']:c for c in (get_case(key,s,b,files) for b in (True,False) for s in SEL)}
    for f in ('libero/lifelong/models/brief.py','libero/lifelong/models/policy_head.py',
              'libero/lifelong/models/modules/transformer_modules.py','caet_v3_exp/model.py'):
        assert sha(BASE/'refs'/key/'src'/f)==files[Path(f).name]
    folder=BASE/'shared'/key
    xs=[]; ys=[]; idx={}; cohort=[]; valid={}
    ref=cases['Random_BC']
    for t in range(6,10):
        rows={r['sample']:r for r in ref['members'][t] if r['task']==t}
        assert all({r['sample']:r for r in c['members'][t] if r['task']==t}==rows for c in cases.values())
        lh=ref['inp']['labels'][str(t)]['sha256']
        assert all(c['inp']['labels'][str(t)]['sha256']==lh for c in cases.values())
        lab=load(folder/('labels%d.pth'%t),lh)
        assert set(rows)==set(lab)
        n0=len(xs)
        for name,row in sorted(rows.items()):
            target=lab[name]
            assert target['sample_sha256']==row['sha256']
            assert all(row[k]==target[k] for k in ('task','demo','u','bc_valid'))
            idx[t,name]=(-1,row['sha256'])
            if not row['bc_valid']:
                continue
            blob=load(folder/'features'/str(t)/name,row['sha256'])
            x=blob['feature'][0]; y=torch.as_tensor(target['next_action']).float()
            assert x.shape==(8,4,512) and x.dtype==torch.float32 and y.shape==(7,)
            idx[t,name]=(len(xs),row['sha256'])
            xs.append(x); ys.append(y);cohort.append(t)
        valid[str(t)]=len(xs)-n0
    x=torch.stack(xs);y=torch.stack(ys)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    cohort=torch.tensor(cohort)
    stages={}
    for t in (7,8,9):
        common=rscale(y[cohort<t])
        old={}; manifests={}; native={}; new=None; current=None
        for s in SEL:
            c=cases[s+'_EX']
            rows=c['members'][t]
            assert rows==cases[s+'_BC']['members'][t]
            pos=[]
            for row in rows:
                i,h=idx[row['task'],row['sample']]
                assert h==row['sha256'] and (i>=0)==row['bc_valid']
                pos.append(i)
            prev=[i for i,r in zip(pos,rows) if i>=0 and r['task']<t]
            cur=[i if r['task']==t else -2 for i,r in zip(pos,rows)]
            if current is None:
                current=cur
                new=[i for i in cur if i>=0]
            assert current==cur and len(new)==valid[str(t)]
            assert len(set(prev))==len(prev)
            old[s]=torch.tensor(prev)
            manifests[s]=pos
            meta=js(c['d']/('EXEC_SCALE_A_%d.json'%t))
            scale=rscale(y[old[s]])
            assert len(prev)==meta['old_eligible'] and torch.equal(scale,torch.tensor(meta['scale']))
            native[s]=scale.to(DEVICE)
        stages[t]=dict(nw=torch.tensor(new),old=old,manifest=manifests,current=current,
                       common=common.to(DEVICE),native=native)
    meta={n:dict(lock=c['cpu']['contract'],acceptance=sha(c['d']/'FINAL_CPU.json'),
          cp=[c['cpu']['checkpoints'][str(t)]['sha256'] for t in range(6,10)],
          manifest=[c['lock']['manifests/task%d.json'%t] for t in range(6,10)]) for n,c in cases.items()}
    status('inputs',id=key,valid=valid,metadata=meta, labels=[ref['inp']['labels'][str(t)]['sha256'] for t in range(6,10)],
           old_counts={t:{s:len(stages[t]['old'][s]) for s in SEL} for t in stages},
           native={t:{s:stages[t]['native'][s].tolist() for s in SEL} for t in stages},
           common={t:stages[t]['common'].tolist() for t in stages})
    return cases,stages,x.to(DEVICE),y.to(DEVICE)


def state_groups(key,cases,t):
    groups={}
    for nm,c in cases.items():
        c.pop('_current_sd',None)
        c['_current_sd']=load_state(c,t)
        h=signature(c['_current_sd'])
        groups.setdefault(h,[]).append(nm)
    status('checkpoint_set',id=key,timing=t,groups=list(groups.values()),signatures=list(groups))
    return groups


def install(net,cases,group,t,h):
    sd=cases[group[0]]['_current_sd']
    assert signature(sd)==h
    net.load_state_dict(sd,strict=True)
    net.eval()
    assert not net.policy_head.low_eval_noise
    assert all(p.requires_grad and p.grad is None for p in net.parameters())


def unchanged(net,h):
    net.eval()
    assert signature(net.state_dict())==h
    assert all(p.grad is None for p in net.parameters())



# Every vector is ordered identically over the non-frozen temporal decoder and
# policy head. An unused embedding (inputs_embeds path) has zero derivative.
def grad(net,loss):
    pp=tuple(net.parameters())
    gg=torch.autograd.grad(loss,pp,allow_unused=True,create_graph=False)
    assert all(g is not None or name.endswith('wte.weight')
               for (name,_),g in zip(net.named_parameters(),gg))
    return torch.cat([(g.detach() if g is not None else torch.zeros_like(p)).reshape(-1)
                      for g,p in zip(gg,pp)])


def aggregate(net,x,y,ids,scale=None,chunk=96):
    assert len(ids)>0 and not net.training
    total=None
    for ix in ids.to(DEVICE).split(chunk):
        a,b=x.index_select(0,ix),y.index_select(0,ix)
        val=net.new(a,b) if scale is None else net.old(a,b,scale)
        g=grad(net,val*(len(ix)/len(ids)))
        if total is None:
            total=g
        else:
            total.add_(g)
    return total


def metric(u,v):
    # Use double-precision dot products for both norms and the numerator.
    return torch.stack([u.dot(u),v.dot(v),u.dot(v)])


def moments(new,ex,cut):
    return torch.stack([metric(new[:cut],ex[:cut]),metric(new[cut:],ex[cut:])])


def cosine(terms):
    a,b,d=terms
    assert a>0 and b>0
    return d/math.sqrt(a*b)


def measured(terms):
    a,b,d=terms
    c=cosine(terms)
    assert all(math.isfinite(v) for v in [a,b,d,c]) and abs(c)<=1.0000001
    return [c,math.sqrt(a),math.sqrt(b),d]


def full(net,x,y,stage,base):
    net.eval()
    cut=sum(p.numel() for p in net.temporal_transformer.parameters())
    gn=aggregate(net,x,y,stage['nw']).double()
    for selector in SEL:
        ids=stage['old'][selector]
        for rule,scale in [('native',stage['native'][selector]),('common',stage['common'])]:
            ge=aggregate(net,x,y,ids,scale).double()
            stat=moments(gn,ge,cut)
            emit('full',**base,sel=selector,rule=rule,n=len(stage['nw']),m=len(ids),
                 all=measured(stat.sum(0).tolist()),decoder=measured(stat[0].tolist()),
                 head=measured(stat[1].tolist()))
            del ge


def matching_batches(stage):
    """Exactly replay the archived epoch-0 positions. No replacement or updates."""
    current=stage['current']
    order=torch.randperm(len(current),generator=torch.Generator().manual_seed(0)).tolist()
    by_sel=stage['manifest']
    audit={s:0 for s in SEL}
    pairs=[]
    for offset in range(0,len(order),10):
        pos=order[offset:offset+10]
        new=[current[j] for j in pos if current[j]>=0]
        old={s:[by_sel[s][j] for j in pos if current[j]==-2 and by_sel[s][j]>=0] for s in SEL}
        for s in SEL:
            audit[s]+=int(bool(new and old[s]))
        if new and all(old.values()):
            pairs.append((offset//10,new,old))
    assert len(pairs)>0
    return pairs,audit,(len(order)+9)//10


def mini(mode,net,x,y,stage,base):
    """Per-batch measurements at a fixed snapshot, not a training trajectory."""
    if mode in ('dropout','swap') and base['timing']!='start':
        return
    if mode=='swap':
        targets=list(SEL)
    else:
        targets=[s for s in SEL if s+'_EX' in base['weights']]
    assert targets
    pairs,eligible,total=matching_batches(stage)
    chosen=pairs
    if mode=='dropout':
        # Uniform, deterministic subset of common usable batches; paired across memories.
        def rk(z):
            return digest(['check-v1',base['id'],base['transition'],z[0]])
        chosen=sorted(sorted(pairs,key=rk)[:64],key=lambda z:z[0])
    assert len(chosen)>=64
    cut=sum(p.numel() for p in net.temporal_transformer.parameters())
    nets=tuple(net.parameters())
    values=[]
    for i,(batch,new,old) in enumerate(chosen):
        if mode=='dropout':
            net.train()
            # Same dropout seed and current rows for each selector, fixed network.
            torch.manual_seed(int(digest(['drop-v1',base['id'],base['transition'],batch])[:8],16))
        else:
            net.eval()
        ids=torch.tensor(new,device=DEVICE)
        ng=grad(net,net.new(x.index_select(0,ids),y.index_select(0,ids))).double()
        net.eval()
        for sel in targets:
            ids=torch.tensor(old[sel],device=DEVICE)
            scale=stage['common'] if mode=='swap' else stage['native'][sel]
            eg=grad(net,net.old(x.index_select(0,ids),y.index_select(0,ids),scale)).double()
            stat=moments(ng,eg,cut)
            values.append(stat)
            del eg
        del ng
    stats=torch.stack(values).cpu().numpy().reshape(len(chosen),len(targets),2,3)
    assert np.isfinite(stats).all()
    for j,sel in enumerate(targets):
        # Save only the six scalar moments. Order = decoder, head. All
        # cosines, norm ratios, signs and denominator checks are reproducible.
        rows=[[int(b),len(n),len(old[sel]),*z.reshape(-1).tolist()]
              for (b,n,old),z in zip(chosen,stats[:,j])]
        emit('batches',**base,sel=sel,rule='common' if mode=='swap' else 'native',
             schedule=mode,total=total,eligible=eligible,paired=len(pairs),
             plan=digest([[b,n,old[sel]] for b,n,old in chosen]),
             new_plan=digest([[b,n] for b,n,old in chosen]),values=rows)
    status('progress',id=base['id'],transition=base['transition'],timing=base['timing'],
           batches=len(chosen),mode=mode)


def run_checkpoint(mode,key,net,cases,stages,t,groups,x,y):
    available()
    pairs=[]
    if t<9:
        pairs.append((t+1,'start'))
    if t>6:
        pairs.append((t,'end'))
    for h,names in groups.items():
        if mode!='full' and not any(n.endswith('_EX') for n in names):
            continue
        install(net,cases,names,t,h)
        for tr,when in pairs:
            base=dict(id=key,transition=tr,timing=when,weights=names)
            if mode=='full':
                full(net,x,y,stages[tr],base)
            else:
                mini(mode,net,x,y,stages[tr],base)
            unchanged(net,h)
        torch.cuda.synchronize()
    status('stage_done',id=key,timing=t,peak_mib=round(torch.cuda.max_memory_allocated()/1024**2,1))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source_hash')
    parser.add_argument('mode',choices=['inventory','full','matched','swap','dropout'])
    parser.add_argument('keys',nargs='*')
    a=parser.parse_args()
    assert __debug__ and torch.cuda.is_available()
    keys=a.keys or KEYS
    assert set(keys).issubset(KEYS) and len(set(keys))==len(keys)
    files=setup()
    net=Net().to(DEVICE).eval()
    src=sha(__file__) if a.source_hash=='auto' else a.source_hash
    status('begin',mode=a.mode,sha=src,keys=keys,torch=torch.__version__,
           device=torch.cuda.get_device_name(),files=files,
           parameters=sum(p.numel() for p in net.parameters()))
    for key in keys:
        cases,stages,x,y=case_data(key,files)
        for t in range(6,10):
            groups=state_groups(key,cases,t)
            if a.mode=='inventory':
                h=next(iter(groups))
                install(net,cases,groups[h],t,h)
                unchanged(net,h)
            else:
                run_checkpoint(a.mode,key,net,cases,stages,t,groups,x,y)
        del cases,stages,x,y
        gc.collect()
        torch.cuda.empty_cache()
        status('ready',id=key,peak_mib=round(torch.cuda.max_memory_allocated()/1024**2,1))
    status('finish',count=len(keys),mode=a.mode)

if __name__=='__main__':
    main()
