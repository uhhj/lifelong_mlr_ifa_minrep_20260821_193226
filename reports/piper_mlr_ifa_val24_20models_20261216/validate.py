"""Run the frozen validation windows only. Generated arrays stay with the private data."""
from pathlib import Path
import sys
import hashlib
import time
import json
import os
import shutil
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
RUN = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(RUN))
from pi_policy import Policy, seed
from inputs import CACHE, SOURCES, NAMES, REF, ROOT, read, sha
from samples import Windows
import numpy as np
import torch

PRIOR = Path(sys.argv[2]).resolve()
PREVIOUS = [19, 22, 28, 31, 40, 49, 52, 58, 61, 70, 79, 85, 91, 97, 100]
ADDED = [4, 7, 10, 13, 16]
EPOCHS = sorted(ADDED + PREVIOUS)


def unique_images(data, begin, size):
    # Each key addresses a single fixed frame of one camera in the dataset.
    keys = [(k, int(j), view) for k, w in data.rc[begin:begin+size] for j in w for view in (0, 1)]
    table, first, restore = {}, [], []
    for i, key in enumerate(keys):
        if key not in table:
            table[key] = len(first)
            first.append(i)
        restore.append(table[key])
    return torch.tensor(first, device='cuda'), torch.tensor(restore, device='cuda')



def save(name, data):
    part = HERE / (name + '.part')
    part.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1))
    os.replace(part, HERE / name)


def verify_data(cfg):
    idx = read(RUN / 'index.json')
    pins = read(RUN / 'inputs.json')
    assert sha(RUN / 'inputs.json') == cfg['source_pins']
    assert sha(RUN / 'index.json') == cfg['input']['index']
    assert sha(RUN / 'windows.npz') == cfg['index_sha'] == idx['index_sha']
    assert all(sha(RUN / k) == v for k, v in cfg['implementation'].items())
    assert sha(RUN / 'clip_base_sha256.json') == cfg['clip_sha']
    assert sha(REF / 'goal_multitask_model_ep96.pth') == pins['goal']
    files = np.load(RUN / 'windows.npz', allow_pickle=False)
    ds = SimpleNamespace(im=[], meta=[], records={'val': []},
                         unit=np.array(cfg['input']['action_units'], dtype=np.float32))
    seen, episodes, allmeta, check = set(), [], [], {}
    for k, (name, cache, source) in enumerate(zip(NAMES, CACHE, SOURCES)):
        spec = pins['data'][name]
        assert sha(source / 'selection.json') == spec['selection']
        for f, sig in spec['cache'].items():
            assert sha(cache/f) == sig, (name, f)
        split = read(source / 'selection.json')['splits']
        for s in ['train', 'val', 'test']:
            ids = split[s]['ids'] if name == 'I1' else [e['id'] for e in split[s]]
            ref = idx['splits'][name][s]
            assert len(ids) == len(set(ids)) == ref['episodes']
            assert not set(ids).intersection(seen)
            seen.update(ids)
            assert hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest() == ref['ids_sha']
            if s == 'val':
                val_ids = set(ids)
        meta = read(cache/'metadata.json')
        assert meta['camera_order'] == ['overhead', 'wrist']
        val = [e for e in meta['episodes'] if e['episode_id'] in val_ids]
        assert len(val) == len(val_ids) == 8 and all(e['split']=='val' for e in val)
        q, a, valid, gaps, t = [np.load(cache/(f+'.npy'), mmap_mode='r') for f in
                               ['state','command','gripper_valid','gap_after','stamps_ns']]
        frames = np.load(cache/'images.npy', mmap_mode='r')
        prefix = np.load(cache/'prefix.npy', mmap_mode='r').reshape(-1,2,3,144,192)
        win = files[name+'_val']
        ref = idx['splits'][name]['val']
        assert win.shape == (ref['windows'],8)
        assert hashlib.sha256(win.astype('<i8').tobytes()).hexdigest() == ref['windows_sha']
        assert np.all(np.diff(win[:,-1]) > 0)
        assert (~valid[win[:,-1]]).sum() == ref['masked']
        assert np.isfinite(q[win[:,-1]]).all() and np.isfinite(a[win[:,-1]]).all()
        num = 0
        for e in val:
            start, stop = e['start'], e['stop']
            rows = win[(win[:,-1]>=start) & (win[:,-1]<stop)]
            assert len(rows) and (np.diff(t[start:stop])>0).all()
            ordinary = rows[rows[:,-1]!=start]
            assert np.array_equal(ordinary, ordinary[:, -1:]+np.arange(-7,1))
            assert (ordinary[:,0] >= start).all() and (ordinary[:,-1]+7<stop).all()
            assert not gaps[ordinary[:,-1:]+np.arange(-7,7)].any()
            if rows[0,-1] == start:
                pos = meta['episodes'].index(e)
                assert np.array_equal(rows[0,:7], len(q)+7*pos+np.arange(7))
            ep = len(episodes)
            episodes.append({'episode':e['episode_id'], 'task':name, 'count':len(rows),
                             'original_rows':stop-start, 'id':ep})
            for w in rows:
                j=w[-1]
                dt = int(t[j])-int(t[start])
                allmeta.append((ep,int(j),int(j-start),dt))
            num += len(rows)
        assert num == len(win)
        ds.meta.append((np.vstack((q, files[name+'_extra'])),a,valid))
        ds.im.append((frames,prefix))
        ds.records['val'].extend((k,w) for w in win)
        check[name]=ref
        print('verified',name,len(val),len(win),flush=True)
    assert len(seen)==198 and len(episodes)==24 and len(allmeta)==4392
    data=Windows(ds,'val')
    ep,j,row,ns=np.asarray(allmeta,dtype=np.int64).T
    assert np.array_equal(j,np.array([w[-1] for _,w in data.rc]))
    state=np.stack([ds.meta[k][0][w[-1]] for k,w in data.rc])
    action=np.stack([ds.meta[k][1][w[-1]] for k,w in data.rc])
    mask=np.array([ds.meta[k][2][w[-1]] for k,w in data.rc])
    assert mask.dtype==np.bool_ and mask.sum()==4293
    np.savez(HERE/'reference.npz',ep=ep,row=row,ns=ns,q=state,a=action,mask=mask,units=ds.unit)
    return data, episodes, check


def main():
    assert ROOT==RUN and HERE!=RUN and PRIOR!=HERE
    previous=read(PRIOR/'inventory.json')
    report=read(PRIOR/'completed.json')
    assert report['epochs']==PREVIOUS and report['windows']==4392
    assert sha(PRIOR/'validate.py')==previous['source_sha256']
    assert sha(PRIOR/'reference.npz')==previous['reference_sha256']
    assert not list(HERE.glob('val_*.npz'))
    cfg=read(RUN/'run_config.json')
    assert read(RUN/'finished.json')['updates']==269600
    seed(cfg['seed'])
    torch.cuda.set_per_process_memory_fraction(.82)
    paths={e:RUN/f'ep{e-1:03d}.pt' for e in EPOCHS}
    pins={p.name:sha(p) for p in paths.values()}
    assert pins['ep099.pt']==read(RUN/'finished.json')['final_sha']
    data,episodes,stats=verify_data(cfg)
    assert all(pins[k]==v for k,v in previous['checkpoints'].items())
    assert sha(RUN/'run_config.json')==previous['cfg_sha256'] and cfg['index_sha']==previous['index_sha256']
    assert stats==previous['split'] and previous['episodes']==episodes
    assert sha(HERE/'reference.npz')==previous['reference_sha256']
    for e in PREVIOUS:
        name=f'val_{e:03d}.npz'
        assert sha(PRIOR/name)==report['prediction_files'][name]
        shutil.copyfile(PRIOR/name,HERE/name)
        assert sha(HERE/name)==report['prediction_files'][name]
    history=read(RUN/'history.json')
    assert [a['epoch'] for a in history]==list(range(1,101))
    kept=[e for e in range(1,101) if (RUN/f'ep{e-1:03d}.pt').exists()]
    assert kept==list(range(1,101,3))
    save('inventory.json',dict(checkpoints=pins,split=stats,episodes=episodes,
        saved_epochs=kept,train_nll={a['epoch']:a['nll'] for a in history if a['epoch'] in EPOCHS},
        prior_scores_sha256=sha(PRIOR/'scores.json'),prior_predictions=report['prediction_files'],
        cfg_sha256=sha(RUN/'run_config.json'),index_sha256=cfg['index_sha'],
        source_sha256=sha(Path(__file__)),reference_sha256=sha(HERE/'reference.npz')))
    ref=np.load(HERE/'reference.npz')
    model=Policy(cfg,checkpoint=False).cuda().eval()
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    assert not model.training and not model.policy_head.low_eval_noise
    loader=torch.utils.data.DataLoader(data,batch_size=10,shuffle=False,num_workers=0,pin_memory=True)
    original_vision=model.vision.forward
    def single_view_call(pixel_values):
        # CLIP in eval mode acts independently per image. No reuse across batches or models.
        z=original_vision(pixel_values=pixel_values.index_select(0,first)).pooler_output
        return SimpleNamespace(pooler_output=z.index_select(0,restore))
    model.vision.forward=single_view_call
    for e in [70]+ADDED:
        p=paths[e]
        t0=time.monotonic()
        ck=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
        assert ck['cfg']==cfg and ck['epoch_index']==e-1 and ck['updates']==e*2696
        assert set(params)==set(ck['params'])
        with torch.no_grad():
            for k,dst in params.items():
                src=ck['params'][k]
                assert src.shape==dst.shape and torch.isfinite(src).all()
                dst.copy_(src)
        del ck
        outputs=[]
        with torch.inference_mode():
            for i,(rgb,q,k,y,m,row) in enumerate(loader):
                begin=i*10
                assert torch.equal(row,torch.arange(begin,begin+len(rgb)))
                rgb,q,k,y,m=(v.cuda(non_blocking=True) for v in (rgb,q,k,y,m))
                if model.vision.forward is single_view_call:
                    first,restore=unique_images(data,begin,len(rgb))
                dist=model(rgb,q,k)
                nll=model.nll(dist,y,m)
                logits=dist.mixture_distribution.logits
                base=dist.component_distribution.base_dist
                mu=base.loc
                chosen=mu[torch.arange(len(k),device=k.device),logits.argmax(1)]
                if i==0:
                    assert m.all()
                    torch.testing.assert_close(nll,-dist.log_prob(y),atol=4e-5,rtol=1e-5)
                outputs.append((nll,chosen,dist.mean,mu,base.scale,logits,y,m))
                if i in (0,1,49,149,249,349,439):
                    torch.cuda.synchronize()
                    print('epoch',e,'rows',begin+len(rgb),'elapsed_sec',round(time.monotonic()-t0,1),
                          'peak_reserved_mib',round(torch.cuda.max_memory_reserved()/2**20),flush=True)
        arr={k:torch.cat(v).cpu().numpy() for k,v in zip(
             ['nll','point','expectation','mu','sigma','logits','target','mask'],zip(*outputs))}
        assert all(len(x)==len(data) and np.isfinite(x).all() for x in arr.values())
        assert np.array_equal(arr['mask'],ref['mask'])
        y=(ref['a']-ref['q'])/ref['units']
        y[~ref['mask'],6]=0
        assert np.allclose(y,arr['target'],rtol=1e-6,atol=1e-7)
        dest=HERE/f'val_{e:03d}.npz'
        if e==70:
            with np.load(dest,allow_pickle=False) as recorded:
                assert set(recorded.files)==set(arr)
                equal={k:bool(np.array_equal(v,recorded[k])) for k,v in arr.items()}
            exact=all(equal.values())
            print('prior replay equality',equal,flush=True)
            if not exact:
                model.vision.forward=original_vision
            save('parity.json',dict(epoch=70,identical=equal,unique_images_enabled=exact))
        else:
            np.savez(dest,**arr)
        print('done',e,float(np.mean(arr['nll'],dtype=np.float64)),flush=True)
        del outputs,arr
    assert all(sha(p)==pins[p.name] for p in paths.values())
    save('completed.json',dict(epochs=EPOCHS,windows=len(data),prediction_files={
         p.name:sha(p) for p in HERE.glob('val_*.npz')},peak_mib=round(torch.cuda.max_memory_reserved()/2**20)))


if __name__=='__main__':
    main()
