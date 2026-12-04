"""Compare archived table images and synchronized joint feedback across two B1 batches."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def data(work, geometry, trial):
    diag = work / 'offline_diagnostics'
    native = diag / 'b1_native_roi_imagenet74_20261203'
    sys.path[:0] = [str(native), str(diag / 'b1_spatial_ablation_20261121_2034')]
    from native_cache import episode_paths
    from fit_gripper import flange
    cache = native / 'ode_cache'
    meta = read(cache / 'metadata.json')
    assert geometry['manifest_sha256'] == meta['manifest_sha256']
    labels = {e['id']: e for e in geometry['train']}
    stamps = np.load(cache / 'stamps_ns.npy', mmap_mode='r')
    state = np.load(cache / 'state.npy', mmap_mode='r')
    command = np.load(cache / 'command.npy', mmap_mode='r')
    with trial.with_suffix('.jsonl').open('rb') as f:
        tip = np.array(json.loads(next(f))['policy']['safety_envelope']['flange_tip_mm'])
    def fk(q):
        t = flange(np.rad2deg(np.atleast_2d(q).astype(float)[:, :6]))
        return t[:, :3, 3] + t[:, :3, :3] @ tip
    return meta['episodes'], labels, stamps, state, command, fk, episode_paths


def run(work, geometry, trial, out):
    episodes, labels, stamps, state, command, fk, paths = data(work, geometry, trial)
    records = []
    images = {}
    for e in episodes:
        eid = e['id']
        label = labels[eid]
        a, b = e['start'], e['stop']
        frames = paths(work, e, stamps[a:b])
        row = dict(id=eid, wood_uv=label['uv'])
        chosen = np.linalg.norm(np.array(label['uv']) - [247,342]) <= 10
        for key, idx in [('close',label['close_index']), ('contact',label['contact_index'])]:
            q = state[a + idx].astype(float)
            orig = frames[idx].parents[3] / 'array/float32/follower_feedback' / (frames[idx].stem + '.npy')
            # Camera capture sets identical filenames for recorded components.
            assert orig.is_file(), orig
            disk = np.load(orig)['data'].ravel()
            assert np.array_equal(disk[:7],q)
            row[key] = dict(frame=idx, q_deg=np.rad2deg(q[:6]).tolist(), xyz=fk(q)[0].tolist(),
                            target_xyz=fk(command[a+idx])[0].tolist(), width=float(q[6]), recorded_feedback=disk[:7].tolist())
        row['in_radius'] = bool(chosen)
        records.append(row)
        if chosen:
            group = []
            for offset in [-8,0,8]:
                i = np.clip(label['contact_index']+offset,0,len(frames)-1)
                group.append(cv2.imread(str(frames[i]))[268:410,175:335])
            images[eid] = group
        if eid.split('_')[1] in ('222344','163019'):
            cv2.imwrite(str(out / (eid[:15]+'_start.png')), cv2.imread(str(frames[0])))
            cv2.imwrite(str(out / (eid[:15]+'_contact.png')), cv2.imread(str(frames[label['contact_index']])))
    for start in range(0,len(images),6):
        strips=[]
        for eid,crops in list(images.items())[start:start+6]:
            rgb=np.hstack(crops)
            rgb=cv2.copyMakeBorder(rgb,20,0,0,0,cv2.BORDER_CONSTANT)
            cv2.putText(rgb, eid[:15], (3,15), cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1)
            strips.append(rgb)
        cv2.imwrite(str(out / f'contact{start}.png'),np.vstack(strips))
    (out/'geometry_private.json').write_text(json.dumps(records,indent=2))


if __name__ == '__main__':
    work, geometry, trial, out = map(Path,sys.argv[1:])
    run(work, read(geometry), trial, out)
