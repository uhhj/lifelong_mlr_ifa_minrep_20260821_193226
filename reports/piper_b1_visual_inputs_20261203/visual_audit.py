"""Verify archived network initialization, native visible chords, and their input scale."""
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(values):
    x=np.asarray(values)
    return dict(n=len(x),minimum=float(x.min()),median=float(np.median(x)),maximum=float(x.max()))


def model_audit(work,candidate):
    base=work/'offline_diagnostics/b1_spatial74_20261202'
    sys.path.insert(0,str(base/'code'))
    out={}
    models={}
    for tag,folder in [('baseline',base),('candidate',candidate)]:
        spec=importlib.util.spec_from_file_location('reviewed_'+tag,folder/'spatial74_policy.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ck=torch.load(folder/'run/epoch_50.pt',map_location='cpu',weights_only=True)
        torch.manual_seed(ck['config']['seed'])
        model=mod.build_spatial_policy(ck['stats'],ck['config'])
        views=model.obs_encoder.key_model_map
        initial={}
        recorded={}
        for view in ('overhead','wrist'):
            named=dict(views[view].named_parameters())
            assert all(p.requires_grad for p in named.values())
            prefix='obs_encoder.key_model_map.'+view+'.'
            initial[view]=named['conv1.weight'].detach().clone()
            recorded[view]=ck['ema'][prefix+'conv1.weight']
            changed=sum(not torch.equal(p,ck['ema'][prefix+n]) for n,p in named.items())
            out[tag+'_'+view]=dict(parameters=sum(p.numel() for p in named.values()),tensors=len(named),
                                      changed_in_ema=changed,trainable_tensors=sum(p.requires_grad for p in named.values()),
                                      fresh_conv1_sha256=hashlib.sha256(initial[view].numpy().tobytes()).hexdigest(),
                                      final_ema_conv1_sha256=hashlib.sha256(recorded[view].numpy().tobytes()).hexdigest())
        assert torch.equal(initial['wrist'],initial['overhead'])
        assert not torch.equal(recorded['wrist'],recorded['overhead'])
        assert views['wrist'].conv1.weight.data_ptr()!=views['overhead'].conv1.weight.data_ptr()
        models[tag]=model.eval()
    return out,models


# Fixed local search windows, recorded by inspecting the untouched 640x480
# photographs before measuring. (line, approximate two boundaries) in the
# 80x80 native crop centered on the independently marked block location.
# These are visible material chords, not a fitted object box.
PLACEMENT={6:(49,18,54),7:(39,17,51),8:(42,20,59),10:(42,16,50),
           11:(52,22,60),15:(45,12,51),21:(45,28,59),23:(58,22,57)}
FIELD_X=(40,24,60)
FIELD_Y=(48,25,65)


def boundaries(image,line,start,end,axis,radius):
    if axis=='y':
        image=image.transpose(1,0,2)
    t=int(round(line))
    profile=image[max(t-1,0):t+2].astype(float).mean(axis=0)
    strength=np.linalg.norm(np.diff(profile,axis=0),axis=-1)
    positions=[]
    contrasts=[]
    for i in (start,end):
        loc=np.arange(max(0,int(np.ceil(i-radius))),min(len(strength),int(np.floor(i+radius))+1))
        k=loc[np.argmax(strength[loc])]
        positions.append(k+.5)
        contrasts.append(float(strength[k]))
    return positions,min(contrasts)


def main(work,refs,out):
    diag=work/'offline_diagnostics'
    saved=diag/'b1_reduced_proprio74_20261203'
    nets,models=model_audit(work,saved)
    old=diag/'b1_vision_contrasts_20261124'
    sys.path.insert(0,str(old))
    from assess import reviewed
    archived_keys=read(refs)
    keys=archived_keys.get('field',archived_keys)
    replay=torch.load(saved/'private_placement_inputs.pt',map_location='cpu',weights_only=True)
    cases=replay['cases']
    labels=sorted([v for v in reviewed(work,old) if v['episode'] in cases],key=lambda v:v['episode'])
    rows=[]
    errors=[]
    def inspect(group,key,image,cache,xy,axes):
        x,y=np.rint(xy).astype(int)
        # cache has BGR order; feed the exact saved overhead tensor to the trained transform.
        tensor=torch.from_numpy(cache[:,:,::-1].copy().transpose(2,0,1)).float()[None].div(255)
        source=tensor.expand(8,-1,-1,-1)
        actual=models['candidate']._crop(source,'overhead')[0][0]
        rgb=((actual*torch.tensor([.229,.224,.225])[:,None,None]+torch.tensor([.485,.456,.406])[:,None,None])*255)
        rendered=rgb.permute(1,2,0).numpy()[:,:,::-1]
        from torch.nn import functional as F
        expected=F.interpolate(tensor[:,:,30:122,:120],size=(128,128),mode='bilinear',align_corners=False)[0,:,8:120,8:120]
        base_actual=models['baseline']._crop(source,'overhead')[0][0]
        base_rgb=(base_actual*torch.tensor([.229,.224,.225])[:,None,None]+torch.tensor([.485,.456,.406])[:,None,None])*255
        base_rendered=base_rgb.permute(1,2,0).numpy()[:,:,::-1]
        errors.append(max(float(np.max(abs(rendered-expected.permute(1,2,0).numpy()[:,:,::-1]*255))),
                          float(np.max(abs(base_rendered-cache[8:120,8:120])))))
        for axis,(line,a,b) in axes.items():
            offset,perp=((x-40,y-40) if axis=='x' else (y-40,x-40))
            pts,contrast=boundaries(image,line+perp,a+offset,b+offset,axis,5)
            size=pts[1]-pts[0]
            def map_coord(u,d,m):
                c=(u+(80 if d=='y' else 0)+.5)/5
                return (c-(30 if d=='y' else 0))*(128/(92 if d=='y' else 120))-.5-8 if m=='candidate' else c-.5-8
            other='y' if axis=='x' else 'x'
            vals={}
            for m,img in [('baseline',base_rendered),('candidate',rendered)]:
                zp=[map_coord(u,axis,m) for u in pts]
                ctl=map_coord(line+perp,other,m)
                measured,cn=boundaries(img,ctl,*zp,axis,1.5)
                vals[m]=[zp[1]-zp[0],measured[1]-measured[0],cn]
            rows.append(dict(group=group,index=key,axis=axis,native_px=size,native_edge_contrast=contrast,values=vals))
    for i,v in enumerate(labels):
        files=sorted((v['folder']/'episode0/camera/color/overhead').glob('*.jpg'),key=lambda f:Decimal(f.stem))[v['first']:]
        native=cv2.imread(str(files[v['close']-18]))
        cached=cases[v['episode']]['obs']['overhead'][0,-1].numpy().transpose(1,2,0)[:,:,::-1]
        cached=np.rint(cached*255).astype(np.uint8)
        expected=cv2.resize(cv2.copyMakeBorder(native,80,80,0,0,cv2.BORDER_CONSTANT),(128,128),interpolation=cv2.INTER_AREA)
        assert np.array_equal(expected,cached)
        inspect('placement',i,native,cached,v['uv'],{'x':PLACEMENT[i]} if i in PLACEMENT else {})
    for group,rr in keys.items():
        folder,=[v for v in (work/'policy_runs').glob('20261202_'+group+'*_B1-pure*') if v.is_dir()]
        history=[json.loads(s) for s in (folder/'inputs.jsonl').read_bytes().splitlines()]
        for i,v in enumerate(rr):
            row=next(z for z in history if z['cameras']['wrist']['host_monotonic_ns']==v['w'] and z['cameras']['wrist']['sequence']==v['seq'])
            native=cv2.imread(str(folder/row['images']['scene']))[:,:640]
            cached=cv2.imread(str(folder/row['images']['model']))[:,:128]
            inspect(group,i,native,cached,v['uv'],dict(x=FIELD_X,y=FIELD_Y))
    aggregate={}
    for group in ('placement','215921','224036'):
        for axis in ('x','y'):
            same=[v for v in rows if v['group']==group and v['axis']==axis]
            if not same:
                continue
            entry=dict(native_px=describe([v['native_px'] for v in same]),
                       native_edge_min_contrast=describe([v['native_edge_contrast'] for v in same]))
            for variant in ('baseline','candidate'):
                entry[variant]=dict(projected_span_px=describe([v['values'][variant][0] for v in same]),
                                  rendered_span_px=describe([v['values'][variant][1] for v in same]),
                                  min_edge_contrast=describe([v['values'][variant][2] for v in same]))
            high=[v for v in same if v['native_edge_contrast']>=8]
            entry['native_contrast_8_sensitivity']={v:describe([z['values'][v][1] for z in high])
                                                  for v in ('baseline','candidate')}
            aggregate[group+'_'+axis]=entry
    assert max(errors)<.001
    ev=dict(networks=nets,spans=aggregate,transform_samples=len(errors),max_tensor_render_error_8bit=max(errors),
            training_recipe_sha256=sha(saved/'train74.py'),overhead_roi=[0,30,120,122],crop=112,cache=128)
    (out/'visual_evidence.json').write_text(json.dumps(ev,indent=2,allow_nan=False)+'\n')
    (out/'private_measurements.json').write_text(json.dumps(rows))


if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode():
        main(*map(Path,sys.argv[1:4]))
