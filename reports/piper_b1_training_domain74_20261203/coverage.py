"""Rebuild the B1 spatial envelope and start-to-grasp J6 from recorded observations."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, distance

# Top-face centres read from pre-close native views and alternating-frame composites.
# Order matches the audited 24 December episode IDs below. Pixel format (u,v), 640 x 480.
DEC_UV = {
    "160316":(261,343), "160522":(261,333), "160618":(269,340), "160709":(256,333),
    "160755":(246,339), "160833":(259,339), "160919":(256,333), "160959":(251,348),
    "161813":(231,338), "161853":(223,330), "161929":(256,337), "162034":(240,335),
    "162104":(226,334), "162136":(230,334), "162410":(240,332), "162508":(257,334),
    "162608":(236,334), "162802":(250,335), "163019":(248,346), "163053":(247,342),
    "163120":(256,345), "163223":(248,342), "163253":(249,344), "163321":(251,343)
}


def read(p):
    return json.loads(p.read_bytes())


def stats(values):
    a = np.asarray(values)
    return dict(zip(("min","q1","p50","q3","max"), np.percentile(a,[0,25,50,75,100],axis=0).round(3).tolist()))


def inside_margin(cloud, point):
    """Signed Euclidean distance to the closest convex polygon segment, positive inside."""
    hull = ConvexHull(cloud)
    vertices = cloud[hull.vertices]
    ends = np.roll(vertices, -1, axis=0)
    edges = ends-vertices
    f = np.clip(((point-vertices)*edges).sum(1)/(edges*edges).sum(1),0,1)
    dist = np.linalg.norm(point-(vertices+f[:,None]*edges),axis=1).min()
    return float(dist if (hull.equations[:,:2]@point+hull.equations[:,2]).max()<=1e-8 else -dist)


def centre(cloud,k):
    """Actual demonstrated location minimizing distance to the kth other demonstration."""
    dd=np.sort(distance.cdist(cloud,cloud),axis=1)
    idx=np.lexsort((np.arange(len(cloud)),dd[:,1:k+1].mean(axis=1),dd[:,k]))[0]
    return int(idx),float(dd[idx,k])


def affine(uv,xy):
    X=np.c_[uv,np.ones(len(uv))]
    init=np.linalg.lstsq(X,xy,rcond=None)[0]
    return least_squares(lambda a:(X@a.reshape(3,2)-xy).ravel(),
                         init.ravel(),loss='huber',f_scale=5).x.reshape(3,2)


def main(work,out,previous):
    diag=work/'offline_diagnostics'
    old=diag/'b1_vision_contrasts_20261124'
    base=diag/'b1_spatial74_20261202'; cache=base/'ode_cache'
    sys.path.insert(0,str(diag/'b1_spatial_ablation_20261121_2034'))
    from fit_gripper import flange
    sys.path.insert(0,str(diag/'b1_native_roi_imagenet74_20261203'))
    from native_cache import episode_paths
    meta=read(cache/'metadata.json'); manifest=read(base/'manifest.json')
    assert hashlib.sha256((base/'manifest.json').read_bytes()).hexdigest()==meta['manifest_sha256']
    assert manifest['episodes']==meta['episodes']
    cal=np.array(read(work/'piper_test_console_pika_b1_full_v1/b1_coupled_calibration.json')['overhead_matrix'])
    geom=read(old/'final.json')['geometry']
    assert np.allclose(cal,geom['table_map'])
    tip=np.array(read(base/'coverage.json')['flange_tip_mm'])
    lab=read(old/'points.json')
    for k,v in read(old/'annotations.json').items(): lab[int(k)].update(v)
    labels={r['episode']:r for r in lab}
    qa=np.load(cache/'state.npy',mmap_mode='r')
    ca=np.load(cache/'command.npy',mmap_mode='r')
    ts=np.load(cache/'stamps_ns.npy',mmap_mode='r')
    points=[]; contact=[]; patched=[]
    patches={'desk_seam_hole':(478,143,534,197),'pink_white_boundary':(334,207,372,252),
             'purple_top_right':(462,341,516,380),'purple_lower_right':(470,439,515,466),
             'red_lower_right':(301,375,342,410)}
    ref=None
    for ep in meta['episodes']:
        eid=ep['id'];a,b=ep['start'],ep['stop']; q=qa[a:b]; cmd=ca[a:b]
        crossings=np.flatnonzero((cmd[:-1,6]>55)&(cmd[1:,6]<=55))+1
        rule='55mm_downcross'
        if not len(crossings):
            assert 49<cmd[0,6]<=55
            relative=cmd[0,6]-2
            crossings=np.flatnonzero((cmd[:-1,6]>relative)&(cmd[1:,6]<=relative))+1
            rule='initial_target_minus_2mm'
        close=int(crossings[0])
        sustained=np.flatnonzero((q[:-2,6]<=49)&(q[1:-1,6]<=49)&(q[2:,6]<=49))
        grasp=int(sustained[sustained>=max(0,close-6)][0])
        batch=eid[:8]
        if batch=='20261123':
            uv=labels[eid]['uv'];assert labels[eid]['train'] and uv is not None
        else:
            uv=DEC_UV[eid.split('_')[1]]
        xy=np.r_[uv,1]@cal
        tr=flange(np.rad2deg(q[grasp:grasp+1,:6].astype(float)))[0]
        grasp_xy=(tr[:3,3]+tr[:3,:3]@tip)[:2]
        contact.append(grasp_xy)
        j6=np.rad2deg(q[:,5].astype(float))
        im=cv2.imread(str(episode_paths(work,ep,ts[a:b])[0]),0)
        if ref is None: ref=im
        align={}
        for name,(x,y,xx,yy) in patches.items():
            templ=ref[y:yy,x:xx]; im_slice=im[y-8:yy+8,x-8:xx+8]
            m=cv2.matchTemplate(im_slice,templ,cv2.TM_CCOEFF_NORMED)
            _,score,_,pos=cv2.minMaxLoc(m)
            if score>=.78:
                align[name]=[pos[0]-8,pos[1]-8]
        patched.append(align)
        points.append(dict(id=eid,batch=batch,uv=list(uv),xy_mm=xy.round(3).tolist(),
                           close_index=close,close_rule=rule,contact_index=grasp,
                           j6_start_deg=round(j6[0],4),j6_close_deg=round(j6[close],4),
                           j6_delta_deg=round(j6[close]-j6[0],4),j6_contact_delta_deg=round(j6[grasp]-j6[0],4)))
    assert len(points)==74 and len(set(r['id'] for r in points))==74
    marks=read(previous)
    field_uv={r['run']:r['anchor_uv'] for r in marks['field'] if r['run'] in ('215921','224036')}
    assert len(field_uv)==2
    xy=np.array([np.r_[r['uv'],1]@cal for r in points]);pix=np.array([r['uv'] for r in points])
    contact=np.array(contact); dec=np.array([r['batch']=='20261202' for r in points])
    old_anchors=[r for r in marks['episodes'] if r['id'].startswith('20261202') and r.get('uv') is not None]
    leave_out={}
    for subset,mask in [('November',~dec),('December',dec)]:
        indices=np.flatnonzero(mask); alt=affine(pix[mask],contact[mask])
        errs=[np.linalg.norm(np.r_[pix[i],1]@affine(pix[indices[indices!=i]],contact[indices[indices!=i]])-contact[i]) for i in indices]
        leave_out[subset]=dict(n=len(indices),fitted_matrix=alt.tolist(),calibration_contact_distance=stats(np.linalg.norm(xy[mask]-contact[mask],axis=1)),own_loo_distance=stats(errs))
    alt_dec=np.array(leave_out['December']['fitted_matrix'])
    xy_alt=xy.copy();xy_alt[dec]=np.c_[pix[dec],np.ones(dec.sum())]@alt_dec
    field={}
    for run,uv in field_uv.items():
        g=np.r_[uv,1]@cal
        field[run]=dict(uv=uv,xy_mm=g.tolist(),margin_full_mm=inside_margin(xy,g),
             margin_nov_mm=inside_margin(xy[~dec],g),margin_dec_mm=inside_margin(xy[dec],g),
             nearest_all_mm=float(np.linalg.norm(xy-g,axis=1).min()),
             nearest_dec_mm=float(np.linalg.norm(xy[dec]-g,axis=1).min()),
             n_within_10mm=int((np.linalg.norm(xy-g,axis=1)<=10).sum()),
             n_within_20mm=int((np.linalg.norm(xy-g,axis=1)<=20).sum()),
             alt_dec_margin_combined_mm=inside_margin(xy_alt,np.r_[uv,1]@alt_dec))
    centers={}
    for k in (5,10,15):
        i,v=centre(xy,k); centers[k]=dict(id=points[i]['id'],uv=points[i]['uv'],xy_mm=points[i]['xy_mm'],radius_mm=v)
    M=stats
    j6={}
    for group,rs in [('nov',points[:50]),('dec',points[50:])]:
        v=np.array([r['j6_delta_deg'] for r in rs]);u=np.array([r['j6_contact_delta_deg'] for r in rs])
        j6[group]=dict(n=len(v),start=M([r['j6_start_deg'] for r in rs]),close=M([r['j6_close_deg'] for r in rs]),
             delta=M(v),contact_delta=M(u),neg=int((v<0).sum()),pos=int((v>0).sum()),
             below_minus1=int((v< -1).sum()),above_plus1=int((v>1).sum()),
             within1=int((abs(v)<=1).sum()),at_or_below_field=[int((v<=f).sum()) for f in (-5.383,-5.208)])
    pairs=geom['pairs']; pairidx={ep:i+1 for i,p in enumerate(pairs) for ep in p}; ev=[]
    assert not set(pairidx)&{r['id'] for r in points}
    for key,r in labels.items():
        if r['train'] or not r.get('uv') or r.get('close') is None or r.get('contact') is None: continue
        g=np.r_[r['uv'],1]@cal
        ev.append(dict(id=key,batch=key[:8],pair=pairidx.get(key),uv=r['uv'],xy_mm=g.tolist(),margin_mm=inside_margin(xy,g),
                       margin_alt_mm=inside_margin(xy_alt,g),nearest_mm=float(np.linalg.norm(xy-g,axis=1).min())))
    assert len(pairidx)==32 and all(k in {r['id'] for r in ev} for k in pairidx)
    ear=diag/'b1-edge.Gpc4Li5x'
    old_map=np.array(read(ear/'view_geometry.json')['archive_matrix'])
    archival=[]
    for row in read(ear/'diag.json')['test']:
        pos=np.r_[row['label'],1]@old_map
        archival.append(dict(id=row['ep'],uv=row['label'],xy_mm=pos.tolist(),margin_mm=inside_margin(xy,pos),
                             margin_alt_mm=inside_margin(xy_alt,pos),close=row['close']))
    assert len(archival)==20 and not {v['id'] for v in archival}&{v['id'] for v in points}
    registration={}
    for name in patches:
        for group,ss in [('nov',patched[:50]),('dec',patched[50:])]:
            vals=np.array([s[name] for s in ss if name in s])
            registration[name+'_'+group]={'n':len(vals),'xy_median_px':np.median(vals,axis=0).tolist() if len(vals) else None,
                 'p90_shift_px':float(np.percentile(np.linalg.norm(vals,axis=1),90)) if len(vals) else None}
    refcent={r['id']:r['uv'] for r in points}
    results=dict(manifest_sha256=meta['manifest_sha256'],matrix=cal.tolist(),table_fit_loo_p50_p90_mm=geom['train_loo_error_mm_p50_p90'],
        train=points,field=field,holdout=ev,separate_nov20=archival,center=centers,j6=j6,registration=registration,contact_crosscheck=leave_out,
        december_prior_anchor_error_px=M([np.linalg.norm(np.asarray(r['uv'])-refcent[r['id']]) for r in old_anchors]),
        december_prior_anchor_n=len(old_anchors))
    (out/'geometry.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:results[k] for k in ['field','center','j6','contact_crosscheck','december_prior_anchor_error_px']}))

if __name__=='__main__':
    main(*map(Path,sys.argv[1:4]))
