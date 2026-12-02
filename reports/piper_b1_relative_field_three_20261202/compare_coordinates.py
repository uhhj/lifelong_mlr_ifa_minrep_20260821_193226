"""Compare the two installed camera-to-table paths at the instant of actual replanning."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from analyze import SESSIONS, KEY, read_rows, digest, stats


def compare(work, output, pictures=False):
    station=work/'piper_test_console_pika_b1_full_v1'
    profile=json.loads((station/'profiles.json').read_bytes())[KEY]
    head=work/profile['alignment']['relative']['checkpoint']
    assert digest(head)==profile['alignment']['relative']['sha256']
    model=torch.load(head,map_location='cpu',weights_only=True)['state']['table'].numpy().astype(float)
    gate=np.array(json.loads((station/'b1_coupled_calibration.json').read_bytes())['overhead_matrix'])
    protocol=work/'offline_diagnostics/b1_spatial74_20261202/run/protocol.json'
    assert json.loads(protocol.read_bytes())['config']['flange_tip_mm']==profile['alignment']['spatial_envelope']['flange_tip_mm']
    assert np.linalg.cond(model[:2])<100
    findings=[]
    for prefix in SESSIONS:
        path=work/'policy_runs'/f'{prefix}_{KEY}.jsonl'
        joins=read_rows(path); capture=path.with_suffix('')
        preds={r['stamp']:r for r in read_rows(capture/'inputs.jsonl')}
        stable=next(r['mono_ns'] for r in joins if r['event']=='gripper_stable')
        sent=[r for r in joins if r.get('mode')=='execute' and 'sent' in r]
        first=next(r['stamp'] for r in sent if r['close_intent'])
        track=[]
        for r in sent:
            stamp=r['stamp']; plan=preds[stamp]['plan']
            if plan['chunk_stamp']!=stamp:
                continue
            pos=np.array(r['tip_xyz_mm'][:2]); a=plan['alignment']['relative_position']
            pu=pos+np.array(a['block_minus_jaw_xy_mm'])
            gu=np.array(r['grasp_alignment']['block_uv'])
            xy=np.r_[gu,1.]@gate
            # The policy logs its table-space point. Invert its own full-rank map to
            # recover the equivalent pixel of its four-frame averaged heatmap point.
            model_uv=(pu-model[2])@np.linalg.inv(model[:2])
            assert np.allclose(pu,np.r_[model_uv,1.]@model)
            same=np.r_[gu,1.]@model
            track.append(dict(t=(stamp-stable)/1e9,stamp=stamp,frame=r['images']['scene'],
              gate_uv=gu,model_uv=model_uv, gap=float(np.linalg.norm(xy-pu)), pixel_gap=float(np.linalg.norm(gu-model_uv)),
              same_pixel_mapping=float(np.linalg.norm(same-xy)), different_pixel=float(np.linalg.norm(same-pu))))
        fields=['pixel_gap','same_pixel_mapping','different_pixel','gap']
        landmarks={'start':track[0], 'around_1p4s':min(track,key=lambda x:abs(x['t']-1.4)),
                   'near_intent':min(track,key=lambda x:abs(x['stamp']-first)), 'end':track[-1]}
        report=dict(session=prefix, plans=len(track), stats={k:stats([p[k] for p in track]) for k in fields},
                    landmarks={key:{k:r[k] for k in ['t',*fields]} for key,r in landmarks.items()})
        findings.append(report)
        if pictures:
            import cv2
            tiles=[]
            for key, r in landmarks.items():
                im=cv2.imread(str(capture/r['frame']))
                for field,color in [('gate_uv',(255,0,255)),('model_uv',(0,255,0))]:
                    cv2.drawMarker(im,tuple(np.round(r[field]).astype(int)),color,cv2.MARKER_CROSS,17,2)
                ov=im[235:450,105:330]; wrist=im[:,640:]
                tile=np.hstack([cv2.resize(ov,(360,344)),cv2.resize(wrist,(458,344))])
                tile=cv2.copyMakeBorder(tile,25,0,0,0,cv2.BORDER_CONSTANT)
                cv2.putText(tile,f"{key} {r['t']:.2f}s : green policy, purple gate; wrist at right",
                    (5,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                tiles.append(tile)
            cv2.imwrite(str(output/(prefix+'_points.jpg')),np.vstack(tiles))
    (output/'coordinate_comparison.json').write_text(json.dumps(findings,indent=2)+'\n')
    for item in findings:
        print(item['session'],{k:round(v['median'],1) for k,v in item['stats'].items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--images',action='store_true')
    a=p.parse_args()
    compare(a.work,a.output,a.images)
