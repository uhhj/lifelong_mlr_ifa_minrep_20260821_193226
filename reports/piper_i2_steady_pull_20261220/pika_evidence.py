"""Post-STOP evidence from existing memory only. No control or motor-write API."""
import json,math,os
from pathlib import Path
COLUMNS=['ns','signed_mm','position_rad','speed_raw','current_mA','status','voltage','bus_current','driver_temp','motor_temp']
def clean(z):
    if isinstance(z,dict):return {k:clean(v)for k,v in z.items()}
    if isinstance(z,(list,tuple)):return [clean(v)for v in z]
    if isinstance(z,float) and not math.isfinite(z):return str(z)
    if isinstance(z,bytes):return z.hex()
    if hasattr(z,'tolist'):return clean(z.tolist())
    return z

def save_after_stop(path,stop_ns,session,state,gripper):
    # Motor API pages through data that the resident proxy already has.
    # Preserve the exact control-error sample even if the proxy has gone away.
    fault=getattr(session,'pika_sample_at_exception',None)
    width=list(state.widths)
    arm=list(state.joints)
    history=[]
    error=None
    try:
        history=gripper.motor_history(stop_ns-6_000_000_000)
    except Exception as exc:
        error=type(exc).__name__+' '+str(exc)
    stamp=(fault.get('measured_at_send_ns')or {}).get('gripper_ns')if fault else None
    match=next((v for v in history if v[0]==stamp),None)
    p=Path(path).with_suffix('')/'pika_motor_history.json'
    p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    rows=dict(stop_ns=stop_ns,clock='monotonic_ns',columns=COLUMNS,rows=history,error=error,
              pending_at_exception=fault,motor_at_exception=match,feedback_ns=stamp,
              width_columns=['ns','signed_mm','status','current_mA'],width_rows=width,
              joint_columns=['last_ns','first_ns','angles_rad'],joint_rows=arm)
    tmp=p.with_suffix('.json.part')
    if p.exists():raise FileExistsError(p.name)
    with tmp.open('x',encoding='utf8')as f:json.dump(clean(rows),f,allow_nan=False,separators=(',',':'))
    os.replace(tmp,p)
    return dict(event='pika_motor_history',file=p.name,samples=len(history),fault_recorded=bool(fault),
                exact_motor_match=match is not None,source_error=error)
