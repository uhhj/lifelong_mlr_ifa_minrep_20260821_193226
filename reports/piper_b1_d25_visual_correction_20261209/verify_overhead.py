"""Check which projected changes exceeded 1 mm when only the overhead block was moved."""
import json
import math
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parent

def read(name):
    return json.loads((root/name).read_bytes())

result=read('overhead/checked.json')
lock=read('../piper_b1_train50_d_20261209/selection.json')
assert all(x==lock['weight'] for x in (result['weight'],read('local_shift/local_shift_results.json')['weight'],
           read('pairs/summary.json')['checkpoint_sha256'],read('recovery/events.json')['checkpoint_sha256']))
rows=result['rows']
assert len(rows)==result['windows']==23 and len({r['rank'] for r in rows})==8
assert result['eligible']==35 and result['calibration_train']==50
assert max(r['sham_mm'] for r in rows)==0
assert len({(r['rank'],r['t']) for r in rows})==len(rows)
assert result['leave_one_out_median_mm']<result['constant_median_mm']
for key in ('image_x','image_y'):
    vals=[];norms=[]
    for row in rows:
        v=row['axes'][key]
        a,b,c,d=v['signed_displacement_for_minus6_minus3_plus3_plus6']
        assert math.isclose((c-b)/2,v['half_difference_3px'],abs_tol=1e-10)
        assert math.isclose((d-a)/2,v['half_difference_6px'],abs_tol=1e-10)
        norms.extend(v['horizontal_movement_norm_mm'])
        vals.append((d-a)/2)
    assert max(norms)<.20
    print(key,'windows',len(vals),'median signed half-difference (mm)',median(vals),'maximum horizontal response (mm)',max(norms))
