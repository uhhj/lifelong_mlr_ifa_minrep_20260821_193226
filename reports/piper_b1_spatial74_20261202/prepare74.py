"""Merge the audited episodes, preserving the original cache and mask definitions."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np


RUN = Path(__file__).resolve().parent
BASE_MANIFEST = '130b51e723fe9839ed6986f0d9bcc7b8035e49ffe103cd8847b837607e1227b9'
ORIGINAL_LABELS = '31d39be374cd2c40486b7ca5893281afd77429f916b8034cd38d8b0e8ce44d52'
# Only current-frame wood detections visually confirmed in the archived native images.
REVIEWED = set('160522 160755 160833 160919 162410 162508 162608 162802 163019 163053 163120 163223 163253 163321'.split())


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def rgb128(image):
    padded = cv2.copyMakeBorder(image, 80, 80, 0, 0, cv2.BORDER_CONSTANT)
    return cv2.resize(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB), (128, 128),
                      interpolation=cv2.INTER_AREA).transpose(2, 0, 1)


def main(work):
    cv2.setNumThreads(1)
    diag = work / 'offline_diagnostics'
    base = diag / 'b1_ode_lerobot_20261123'
    prior = diag / 'b1_spatial_ode_20261201/matched_seed'
    assert sha(base/'selection.json') == BASE_MANIFEST
    assert sha(prior/'supervision.npz') == ORIGINAL_LABELS
    sys.path[:0] = [str(prior), str(diag/'b1_spatial_ablation_20261121_2034'),
                    str(work/'piper_test_console_pika_b1_full_v1')]
    from prepare import model_pixels, phase_axes
    from fit_gripper import flange
    from block_track import detect
    from b1_alignment_gate import wrist_block

    original = base / 'ode_cache'
    meta = read(original/'metadata.json')
    old = meta['rows']
    assert old == 9731 and meta['manifest_sha256'] == BASE_MANIFEST
    assigned = read(RUN/'direction_24.json')['assignments']
    entries = sorted((r for group in assigned.values() for r in group), key=lambda r: r['id'])
    old_ids = set(read(base/'selection.json')['selected_ids'])
    new_ids = {r['id'] for r in entries}
    assert len(entries) == len(new_ids) == 24 and len(old_ids) == 50 and not new_ids & old_ids
    evaluation = read(prior/'episode_outcomes.json')
    eval_ids = {r['episode'] for r in evaluation['windows']} | {ep for r in evaluation['swaps'] for ep in r['pair']}
    for file in ('regression.json','archive.json'):
        eval_ids.update(read(next(diag.glob('b1-fused.*/'+file)))['episodes'])
    assert len(eval_ids) == 52 and not eval_ids & (old_ids | new_ids)
    episodes = list(meta['episodes'])
    assert {e['id'] for e in episodes} == old_ids
    books = []
    for r in entries:
        ep = work/'recordings'/r['id']
        assert sha(ep/'alignment.jsonl') == r['alignment_sha256']
        s = read(ep/'episode_summary.json')
        assert (s['task'], s['outcome'], s['valid_feedback']) == ('B1', 'success', s['pairs'])
        rows = [json.loads(line) for line in (ep/'alignment.jsonl').read_bytes().splitlines()]
        first = next(i for i, row in enumerate(rows) if row['target'])
        assert len(rows)-first == s['valid_targets'] and all(t['target'] for t in rows[first:])
        start = episodes[-1]['stop']
        stop = start+len(rows)-first
        episodes.append(dict(id=r['id'], start=start, stop=stop))
        books.append((ep, first, rows[first:], r, start, stop))
    manifest = dict(task='B1', original_selection_sha256=BASE_MANIFEST,
                    additional_selection_sha256=sha(RUN/'direction_24.json'), episodes=episodes)
    write(RUN/'manifest.json', manifest)
    total = episodes[-1]['stop']
    orig_coverage = read(prior/'coverage.json')
    tip = np.array(orig_coverage['flange_tip_mm'])
    suggestions = read(RUN/'label_suggestions.json')
    coverage, corrected, grid = dict(orig_coverage['episodes']), {}, {}
    with tempfile.TemporaryDirectory(dir=RUN) as stage:
        cache = Path(stage)/'cache'
        cache.mkdir()
        arrays = {}
        for name in ('head_camera','wrist_camera','state','command','action','stamps_ns'):
            src = np.load(original/(name+'.npy'), mmap_mode='r')
            dest = np.lib.format.open_memmap(cache/(name+'.npy'), mode='w+', dtype=src.dtype,
                                             shape=(total,*src.shape[1:]))
            dest[:old] = src
            assert np.array_equal(dest[:old],src)
            arrays[name] = dest
        with np.load(prior/'supervision.npz',allow_pickle=False) as archive:
            labels = {k:np.zeros((total,*archive[k].shape[1:]),dtype=archive[k].dtype) for k in archive}
            for k in archive: labels[k][:old] = archive[k]
        labels['grip_valid'] = np.ones(total,bool)
        for ep, first, rows, record, start, stop in books:
            s = slice(start,stop)
            def vectors(key):
                return np.array([[*v[key]['joints_rad'],v[key]['gripper_mm']] for v in rows], dtype=np.float32)
            state, cmd = vectors('feedback'), vectors('target')
            stamps = np.array([v['sample_monotonic_ns'] for v in rows],dtype=np.int64)
            assert np.all(np.diff(stamps)>0) and np.isfinite(state).all() and np.isfinite(cmd).all()
            bad = np.flatnonzero(cmd[:,6]<0)
            for j in bad:
                assert j>0 and j+1<len(rows) and -.5 <= cmd[j,6]<0 <= cmd[j-1,6] and cmd[j+1,6]>=0
                labels['grip_valid'][start+j]=False
                cmd[j,6]=cmd[j-1,6]
            corrected[ep.name]=[int(j+first) for j in bad]
            arrays['state'][s]=state; arrays['command'][s]=cmd; arrays['stamps_ns'][s]=stamps
            arrays['action'][start]=state[0]; arrays['action'][start+1:stop]=cmd[:-1]
            poses=flange(np.rad2deg(state[:,:6].astype(float)))
            tips=poses[:,:3,3]+poses[:,:3,:3]@tip
            poses=flange(np.rad2deg(cmd[:,:6].astype(float)))
            targets=poses[:,:3,3]+poses[:,:3,:3]@tip
            close=int(np.flatnonzero((cmd[:-1,6]>55)&(cmd[1:,6]<=55))[0]+1)
            contact=next(j for j in range(max(0,close-6),len(rows)-2) if np.all(state[j:j+3,6]<=49))
            target=tips[contact]
            axes=phase_axes(tips,targets,stamps,target,close)
            labels['critical_axis'][s]=axes
            expected=[win['frame']-first for win in record['windows']]
            assert all(7<=j and j+8<len(rows) for j in expected)
            grid[ep.name]=dict(sampled=len(expected), horizontal=sum(int(np.any(axes[j,:2])) for j in expected))
            gap=tips[:,2]-target[2]
            eligible=(np.arange(len(rows))<close)&(np.linalg.norm(tips[:,:2]-target[:2],axis=1)<=65)&(gap>=-5)&(gap<=60)
            labels['wrist_reviewed'][s]=eligible; labels['wrist_gap'][s]=gap
            detected=np.zeros(len(rows),bool)
            reviewed=ep.name[9:15] in REVIEWED
            mark=suggestions[ep.name]
            for role,key in [('overhead','head_camera'),('wrist','wrist_camera')]:
                paths=sorted((ep/'episode0/camera/color'/role).glob('*.jpg'))[first:]
                assert len(paths)==len(rows)
                for j,path in enumerate(paths):
                    image=cv2.imread(str(path))
                    assert image is not None and image.shape==(480,640,3)
                    assert abs(float(path.stem)-stamps[j]/1e9)<.000000502
                    arrays[key][start+j]=rgb128(image)
                    if role=='wrist' and eligible[j]:
                        detected[j]=wrist_block(image) is not None
                    if role=='overhead' and j<close and reviewed:
                        uv=detect(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                        if uv is not None and np.linalg.norm(np.array(mark['wood'])-uv)<=8:
                            labels['overhead_uv'][start+j,0]=model_pixels(uv)
                            labels['overhead_valid'][start+j,0]=True
            labels['wrist_valid'][s]=detected & (np.convolve(detected,np.ones(3),mode='same')>=2)
            coverage[ep.name]=dict(wood=int(labels['overhead_valid'][s,0].sum()),jaws=0,
                wrist=int(labels['wrist_valid'][s].sum()),wrist_reviewed=int(eligible.sum()),
                horizontal=int(np.any(axes[:,:2],axis=1).sum()),descent=int((axes[:,2]!=0).sum()))
            print('prepared',ep.name,stop-start,grid[ep.name],flush=True)
        for a in arrays.values(): a.flush()
        dt=np.concatenate([np.diff(arrays['stamps_ns'][e['start']:e['stop']]) for e in episodes])*1e-6
        dif=np.concatenate([abs(np.diff(arrays['command'][e['start']:e['stop']],axis=0)) for e in episodes])
        np.save(cache/'episode_ends.npy',np.array([e['stop'] for e in episodes],dtype=np.int64))
        meta.update(rows=total,train_episodes=74,episodes=episodes,manifest_sha256=sha(RUN/'manifest.json'),
                    command_step_median_abs=np.median(dif,axis=0).tolist(),source_format='original cache + audited AgileX RGB',
                    source_interval_ms_p01_median_p99=np.percentile(dt,[1,50,99]).tolist())
        meta.pop('source_path',None)
        write(cache/'metadata.json',meta)
        np.savez(RUN/'supervision.npz',**labels)
        write(RUN/'coverage.json',dict(episodes=coverage,rows=total,manifest_sha256=meta['manifest_sha256'],
              supervision_sha256=sha(RUN/'supervision.npz'),flange_tip_mm=tip.tolist(),
              original_rows=old,new_rows=total-old,masked_gripper=corrected,audited_windows=grid,
              evaluation_disjoint_count=len(eval_ids)))
        cache.rename(RUN/'ode_cache')
    print('74 episodes ready',total,'training frames',flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
