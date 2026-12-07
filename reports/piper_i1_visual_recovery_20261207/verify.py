"""Verify the CPU rerun against the frozen split and published EMA50 audit."""
from pathlib import Path
import json
import sys
from statistics import median

here = Path(__file__).resolve().parent
train = here.parent / 'piper_i1_ode_state_20261207'
def read(path):
    return json.loads(path.read_bytes())

result = read(Path(sys.argv[1]))
assert result['train_index'] == read(train / 'preflight.json')['index_sha256']['train']
holdout = read(train / 'offline_evaluation.json')['groups']
result['history_and_test'] = {}
for g in ['clean', 'noise', 'zero']:
    assert result['epochs']['checkpoints'][g+'50']['sha'] == holdout[g]['checkpoint_sha256']
    hist = read(train / (g+'_history.json'))
    assert len(hist) == 50 and hist[-1]['epoch'] == 50
    best = min(hist, key=lambda item: item['val']['joint_mae_deg'])
    swap = holdout[g]['swap_outcomes']
    assert len(swap) == 26
    result['history_and_test'][g] = {
        'min_val_mae_epoch': best['epoch'],
        'min_val_mae_deg': round(best['val']['joint_mae_deg'], 4),
        'last_val_mae_deg': round(hist[-1]['val']['joint_mae_deg'], 4),
        'shift_gt_1': sum(x['shift_mm'] > 1 for x in swap),
        'toward_gt_1': sum(x['projection_mm'] > 1 for x in swap),
        'median_shift_mm': round(median(x['shift_mm'] for x in swap), 3),
    }
    assert result['epochs']['checkpoints'][g+'50']['field_medians'][1] == result['cross'][g]['FFF']['med']
    assert result['coverage']['matched_predictions']['x96_drift5'][g]['median'] == result['cross'][g]['TTT']['med']
print(json.dumps(result, indent=2, allow_nan=False))
