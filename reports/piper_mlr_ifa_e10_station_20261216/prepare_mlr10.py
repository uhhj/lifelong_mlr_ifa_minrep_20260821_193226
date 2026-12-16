"""Prepare additive selectors for the PiPER console in a sibling staging directory."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

BASE = {"runner.py":"872b201edaa55fde8377fc79d24680fd942ef6a243f500811708d7aa80c9583e",
        "desktop.py":"978b636e90bdf41c62fc90de06a1ce9b0335cd67ee728fc0036a980c7d1c977b",
        "profiles.json":"82b1ad62c6c522be2ee72e1fda7b77196dcdd110dfe4091ee92924b2a90ed6a6"}
TASKS = {"B1":("B1-Train50-D25-20261209",30,70),
         "I1":("I1-Train50-D35-20261208",30,70),
         "B3":("B3-Drawer-D10-20261210",5,55)}
KEYS={task:f"{task}-MLR-IFA-E10-20261216" for task in TASKS}
SHA="ea590e31fb1186788286cec6d23324e1945d946e99bfc5f6b6de0457a215e1d5"
CFG="e52fc9df1e2e6f8d2659c97d0f1f76e7e030b6186f023a0c8021a0be458b9b26"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(src, a, b):
    assert src.count(a)==1, a
    return src.replace(a,b)


def build(panel, stage):
    assert stage != panel and stage.parent==panel.parent
    assert all(sha(panel/f)==v for f,v in BASE.items())
    run=panel.parent/"offline_training/mlr_ifa_b1_i1_drawer_20261214"
    assert sha(run/'ep009.pt')==SHA and sha(run/'run_config.json')==CFG
    cfg=json.loads((run/"run_config.json").read_bytes())
    profiles=json.loads((panel/"profiles.json").read_bytes())
    for task,(old_key,close_mm,open_mm) in TASKS.items():
        original=profiles[old_key]
        idx=cfg["input"]["names"].index(task)
        shared={k:original[k] for k in ("task","label","execution_mode","fps","end_mode","duration",
                "start_range","recorded_start_range") if k in original}
        assert shared["task"]==task and shared["execution_mode"]=="i1_native_can"
        assert original['gripper_transport']=='pika_usb17'
        profiles[KEYS[task]]=dict(**shared, family="MLR+IFA", predictor="mlr_ifa10",
            version=f"三任务预训练 E10 · {close_mm}/{open_mm} mm", epoch=10, updates=26960,
            task_index=idx, instruction=cfg["input"]["commands"][idx], representation="joint_delta",
            checkpoint=str((run/"ep009.pt").relative_to(panel.parent)),sha256=SHA,config_sha256=CFG,
            gripper_transport="pika_usb17",gripper_close_mm=close_mm,gripper_open_mm=open_mm)
    (stage/"profiles.json").write_text(json.dumps(profiles,ensure_ascii=False,indent=2)+"\n")
    code=(panel/"runner.py").read_text()
    code=replace(code, 'def load_policy(profile):', '''def load_policy(profile):
    if profile.get('predictor') == 'mlr_ifa10':
        from mlr_ifa_policy import MLRPredictor
        return MLRPredictor(profile)''')
    code=replace(code, 'if (task == "B1-Train50-D25-20261209" or PROFILES.get(task, {}).get("task") == "B3")',
                 '''if (task == "B1-Train50-D25-20261209" or PROFILES.get(task, {}).get("task") == "B3"
            or PROFILES.get(task, {}).get("predictor") == "mlr_ifa10")''')
    code=replace(code,'''    if native_i1 and ((profile['task'] not in ('I1', 'B3') and task != 'B1-Train50-D25-20261209') or profile['family'] != 'ODE'
                      or evidence.get('native_can_offline_verified') is not True):
        raise ValueError('I1 原生 CAN 版本尚未完成离线回放核验')''','''    legacy_ode = (profile['family'] == 'ODE' and
                  (profile['task'] in ('I1', 'B3') or task == 'B1-Train50-D25-20261209'))
    pretrain = (profile.get('predictor') == 'mlr_ifa10' and profile['family'] == 'MLR+IFA'
                and profile['task'] in ('B1','I1','B3') and i1_pika_usb17)
    if native_i1 and (not (legacy_ode or pretrain) or evidence.get('native_can_offline_verified') is not True):
        raise ValueError('当前策略尚未完成离线回放核验')''')
    code=replace(code,'if q is not None and profile.get("predictor") == "b3_state5":',
                 'if q is not None and profile.get("predictor") in ("b3_state5", "mlr_ifa10"):')
    code=replace(code,"if profile['family'] in ('ODE','SmolVLA'):","if profile['family'] in ('ODE','SmolVLA','MLR+IFA'):")
    code=replace(code,"        if self.native_binary and not self.state.active:",'''        if not self.state.active and self.i1_pika_usb17 and self.profile.get('predictor') == 'mlr_ifa10':
            row['pika_target_mm'] = pika_binary_goal(self.profile, msg['p'][6], msg['q'][6])
        if self.native_binary and not self.state.active:''')
    code=replace(code,"if prediction_row and 'pika_decision_feedback_mm' in prediction_row:",
                 "if prediction_row and 'pika_target_mm' in prediction_row:")
    ui=(panel/"desktop.py").read_text()
    ui=replace(ui,'''            self.detail.set(f"{transport} · {self.profile['duration']:.1f} 秒 · EMA {self.profile['sha256'][:12]}")''',
        '''            name = 'MLR+IFA E10' if self.profile.get('predictor') == 'mlr_ifa10' else 'EMA'
            self.detail.set(f"{transport} · {self.profile['duration']:.1f} 秒 · {name} {self.profile['sha256'][:12]}")''')
    for name,body in [('desktop.py',ui),('runner.py',code)]:
        compile(body,name,'exec')
        (stage/name).write_text(body)
    for p in panel.glob("*.py"):
        if p.name not in BASE and p.name!='mlr_ifa_policy.py':
            shutil.copy2(p,stage/p.name)
    for p in ['pika17_guard','pika_vendor']:
        shutil.copytree(panel/p,stage/p,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(panel/'sdk_python',stage/'sdk_python')
    return list(KEYS.values())


if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1]).resolve(),Path(__file__).resolve().parent)))
