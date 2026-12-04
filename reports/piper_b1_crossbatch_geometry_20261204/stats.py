"""Summarize matched pixel neighborhoods without inferring a mechanical zero from endpoint differences."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from geometry import data, read


def quant(a):
    return np.percentile(a,[25,50,75],axis=0).round(3).tolist()


def run(work,geo,trial,out):
    _,_,_,_,_,fk,_=data(work,geo,trial)
    rows=read(out/'geometry_private.json')
    pads={r['id']:r for r in read(out/'pad_uv.json')}
    mat=np.array(geo['matrix'])
    lat=np.array([-.033699,.999432]);rad=np.array([lat[1],-lat[0]])
    def block(row):
        return np.r_[row['wood_uv'],1.]@mat
    def side(row,key,event):
        return (np.array(row[event][key])[:2]-block(row))@lat
    def batch(name,pool):
        return [r for r in pool if r['id'].startswith(name)]
    near=[r for r in rows if r['in_radius']]
    summaries={}
    for radius in [2,3,5,10,20,1000]:
        rs=[r for r in rows if np.linalg.norm(np.array(r['wood_uv'])-[247,342])<=radius]
        nov,dec=[batch(n,rs) for n in ('20261123','20261202')]
        by={}
        for name,group in [('nov',nov),('dec',dec)]:
            by[name]={'n':len(group)}
            for ev in ('close','contact'):
                by[name][ev]={
                    'xyz_mm_q1_med_q3':quant([r[ev]['xyz'] for r in group]),
                    'q_deg_q1_med_q3':quant([r[ev]['q_deg'] for r in group]),
                    'side_rel_mm_q1_med_q3':quant([side(r,'xyz',ev) for r in group]),
                    'command_rel_mm_q1_med_q3':quant([side(r,'target_xyz',ev) for r in group])}
        rng=np.random.default_rng(4832)
        nv=np.array([side(r,'xyz','contact') for r in nov])
        dv=np.array([side(r,'xyz','contact') for r in dec])
        boot=np.median(rng.choice(dv,(10000,len(dv)),replace=True),axis=1)-np.median(rng.choice(nv,(10000,len(nv)),replace=True),axis=1)
        by['dec_minus_nov_contact_rel_mm']=round(float(np.median(dv)-np.median(nv)),3)
        by['descriptive_bootstrap_p025_p975_mm']=np.percentile(boot,[2.5,97.5]).round(3).tolist()
        summaries[str(radius)]=by
    pivots={}
    nov=batch('20261123',near);dec=batch('20261202',near)
    def matched(a,b):
        qa=np.array(a['contact']['q_deg']);qb=np.array(b['contact']['q_deg'])
        base=np.array(a['contact']['xyz'])
        q=qa.copy();q[0]=qb[0]
        xyz=fk(np.deg2rad(q))[0]
        return dict(nov=a['id'],dec=b['id'],pixel_distance=float(np.linalg.norm(np.array(a['wood_uv'])-b['wood_uv'])),
                    feedback_side_dec_minus_nov_mm=float(side(b,'xyz','contact')-side(a,'xyz','contact')),
                    command_side_dec_minus_nov_mm=float(side(b,'target_xyz','contact')-side(a,'target_xyz','contact')),
                    joint_delta_deg=(qb-qa).round(3).tolist(),
                    j1_only_base_y_delta_mm=float(xyz[1]-base[1]),
                    observed_base_y_delta_mm=float(b['contact']['xyz'][1]-base[1]))
    cost=cdist([r['wood_uv'] for r in nov],[r['wood_uv'] for r in dec])
    i,j=linear_sum_assignment(cost)
    pivots['minimum_total_pixel_distance']=[matched(nov[a],dec[b]) for a,b in zip(i,j)]
    key=next(r for r in nov if '_222344_' in r['id'])
    pivots['specified']=[matched(key,r) for r in dec if '_163019_' in r['id'] or '_163253_' in r['id']]
    # Records are event summaries, not demonstration streams.
    table=[]
    for r in near:
        p=pads[r['id']]
        table.append(dict(id=r['id'],wood_uv=r['wood_uv'],events={
            ev:dict(frame=r[ev]['frame'],xyz=np.round(r[ev]['xyz'],2).tolist(),q_deg=np.round(r[ev]['q_deg'],2).tolist(),
                    command_xyz=np.round(r[ev]['target_xyz'],2).tolist(),jaw_uv=p[ev+'_center_uv'],
                    width_mm=round(r[ev]['width'],2)) for ev in ('close','contact')}))
    pixels={}
    for name,sub in [('nov',nov),('dec',dec)]:
        pixels[name]={}
        for ev in ('close','contact'):
            obs=[(pads[r['id']][ev+'_center_uv'],r['wood_uv']) for r in sub if pads[r['id']][ev+'_center_uv']]
            pixels[name][ev]=dict(n=len(obs),center_median=np.median([p for p,_ in obs],axis=0).round(2).tolist(),
                 jaw_minus_initial_block_median=np.median([np.array(p)-w for p,w in obs],axis=0).round(2).tolist())
    return dict(manifest=geo['manifest_sha256'],groups=summaries,matched_pairs=pivots,pixel_summary=pixels,rows=table)


if __name__=='__main__':
    w,g,t,o=map(Path,sys.argv[1:])
    (o/'audit.json').write_text(json.dumps(run(w,read(g),t,o),indent=2,allow_nan=False))
