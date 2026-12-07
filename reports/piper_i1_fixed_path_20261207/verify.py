"""Verify field and match summaries without exporting any per-frame recording."""
import json
from pathlib import Path
import sys

d = json.loads(Path(sys.argv[1]).read_bytes())
reports = Path(__file__).resolve().parent.parent
previous = json.loads((reports / 'piper_i1_field_failure_20261207/evidence.json').read_bytes())
trial = previous['trials'][-1]
assert d['receipt']['execution_log_sha256'] == trial['log_sha256']
assert d['field_uv'] == trial['wood_xy']
assert d['matches']['start']['deg'] == trial['pose_max_delta_to_preset_deg']
assert d['matches']['wood']['px'] == trial['nearest_train_wood_px']
assert d['matches']['start']['xy'] == previous['preset_demo']['wood_xy']
assert d['field']['height']['45']['step'] == 50
for key in ('start','wood'):
    m = d['matches'][key]
    assert m['after_45']['frames'] == 20 and not m['gaps_before_close']
    assert abs(m['after_45']['end']['xyz'][2] - m['profile']['height']['45']['xyz'][2] - m['after_45']['dz']) < .002
    m['at_45_s'] = m['profile']['height']['45']['sec']
    for k in ('initial','contact','profile','at_40_45'):
        del m[k]
    del m['after_45']['end']
del d['matches']['wood_under_2deg']
d['field_at_45_s'] = d.pop('field')['height']['45']['sec']
print(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False))
