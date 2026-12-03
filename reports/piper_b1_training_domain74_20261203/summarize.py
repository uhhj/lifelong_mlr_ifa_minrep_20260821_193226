"""Publish aggregates, check marker uncertainty and compare the same natural windows."""
from pathlib import Path
import json,sys
import numpy as np
from coverage import inside_margin


def main(out):
    read=lambda n:json.loads((out/n).read_bytes())
    g=read('geometry.json'); r=read('replay.json')
    table=np.array(g['matrix']); observations=g['train']
    xy=np.array([x['xy_mm'] for x in observations])
    is_dec=np.array([x['batch']=='20261202' for x in observations])
    dec_anchor_sensitivity={}
    for key,f in g['field'].items():
        margins={}
        for resolution in [4,8]:
            vv=[]
            for a in np.linspace(0,2*np.pi,72,endpoint=False):
                # Shift only December annotations together; fixed physical map and field marks.
                variant=xy.copy()
                variant[is_dec]+=resolution*np.array([np.cos(a),np.sin(a)])@table[:2]
                vv.append(inside_margin(variant,np.array(f['xy_mm'])))
            margins[str(resolution)]=[min(vv),max(vv)]
        dec_anchor_sensitivity[key]=margins
    rng=np.random.default_rng(155);primary=[x for x in r['windows'] if x['gap']==18 and x['id'].startswith('20261123')]
    delta=np.array([np.abs(x['model']['native']['feedback_error_mm'])-np.abs(x['model']['weak']['feedback_error_mm']) for x in primary])
    assert len(np.unique([x['id'] for x in primary]))==len(primary)==23
    # Resample complete pairs, do not turn multiple windows into independent examples.
    bootstrap=np.median(delta[rng.integers(0,len(delta),(10000,len(delta)))],axis=1)
    pair_stats=dict(n=len(delta),median_native_minus_weak_absolute_mm=np.median(delta,axis=0).tolist(),
        reduced_error_over_1mm=(delta< -1).sum(0).tolist(),increased_error_over_1mm=(delta>1).sum(0).tolist(),
        bootstrap_median_interval_mm=np.percentile(bootstrap,[2.5,97.5],axis=0).tolist())
    loc={}
    for field,f in g['field'].items():
        for batch in ('20261123','20261202'):
            group=[x for x in observations if x['batch']==batch and np.linalg.norm(np.array(x['xy_mm'])-f['xy_mm'])<=20]
            vals=[x['j6_delta_deg'] for x in group]
            loc[batch+'_'+field]=dict(n=len(vals),median_delta_deg=float(np.median(vals)),count_le_minus5_2=sum(x<=-5.2 for x in vals))
    ch=np.array(g['center']['10']['uv']); dc=np.r_[ch,1]@np.array(g['contact_crosscheck']['December']['fitted_matrix'])
    doc=dict(weights_sha256=r['weights_sha256'],prior_cache_reproduced=r['checked_prior_cache'],metrics=r['metrics'],
             paired_error=pair_stats,december_mark_shift_margin_ranges_mm=dec_anchor_sensitivity,
             near_test_j6_20mm=loc,december_grasp_tcp_proxy_at_reference_center_mm=dc.tolist())
    (out/'summary.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in doc.items() if k!='metrics'}))


if __name__=='__main__':
    main(Path(sys.argv[1]))
