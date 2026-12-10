"""Summarize approach geometry and aperture traces for the three restored C10 trials."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def module(folder, filename):
    path = Path(__file__).resolve().parents[1] / folder / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


trajectory = module("piper_b3_early_late_alignment_20261210", "trajectory.py")
landmarks = module("piper_b3_c10_open60_field_20261210", "audit.py").landmarks
rows, rd = trajectory.rows, trajectory.rd
EARLY = ("143319","143524")
INTERMEDIATE = ("161851","162003","162238","165344")
LATEST = ("185124","185250","185443")


def field(project):
    folder=project/'agilex_data_tools/policy_runs'
    trajectory.EARLY, trajectory.INTERMEDIATE, trajectory.LATEST = EARLY, INTERMEDIATE, LATEST
    out=trajectory.analyze(project)
    landmarks_by_stamp=landmarks(project, (*EARLY,*INTERMEDIATE,*LATEST))
    for key,r in out.items():
        path,=folder.glob(f'20261210_{key}_*B3*.jsonl')
        ev=rows(path)
        t0=next(x['mono_ns'] for x in ev if x['event']=='start')
        sent=[x for x in ev if x.get('sent') and x.get('mode')=='execute']
        elapsed=np.array([(x['mono_ns']-t0)*1e-9 for x in sent])
        pred=np.array([x['p'][6] for x in sent]); act=np.array([x['measured_at_send'][6] for x in sent]); cmd=np.array([x['sent'][6] for x in sent])
        first=lambda a:next((rd(t) for t,v in zip(elapsed,a) if v<50),None)
        ref_time=r['closest']['time']
        cutoff=(elapsed<=ref_time+.0005)
        r['jaw']=dict(measured_minmax=rd([act.min(),act.max()]),pred_minmax=rd([pred.min(),pred.max()]),command_minmax=rd([cmd.min(),cmd.max()]),feedback_below50_s=first(act),before_closest_median_abs_cmd_minus_model_mm=rd(np.median(abs(cmd-pred)[cutoff])),measured_cmd_at_last=rd([act[-1],cmd[-1]]),last_s=rd(elapsed[-1]),firsthalf=rd([act[np.argmin(abs(elapsed-.5))],cmd[np.argmin(abs(elapsed-.5))]]))
        r['end_s']=rd((ev[-1]['mono_ns']-t0)*1e-9)
        r['last_event']=ev[-1]['outcome']
        r['landmarks']=landmarks_by_stamp[key]
        if key in LATEST:
            fs=[e for e in ev if 'fault' in e['event']]
            r['fault']=[{k:e[k] for k in ('event','axes','previous_sent','measured_at_send','prediction','reason','detail') if k in e} for e in fs][-3:]
            r['progress']=[dict(t=rd(elapsed[j]),feedback=rd(act[j]),target=rd(cmd[j]),net=rd(pred[j])) for t in (1,2,2.5,3,3.5,4,4.5,5) if t<elapsed[-1] for j in [int(np.argmin(abs(elapsed-t)))]]
    return out


if __name__=="__main__":
    print(json.dumps(field(Path(sys.argv[1])), ensure_ascii=False))
