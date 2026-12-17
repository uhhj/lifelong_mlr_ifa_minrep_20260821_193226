"""Prepare an isolated console copy and Qt panel. Run after select_home.py."""
import json, math, tempfile, shutil, os, hashlib, difflib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
I=D.parent
P=I.parents[1]
T=P/'agilex_data_tools'
S=T/'piper_test_console_pika_b1_full_v1'
M=P/'official_ui_teleop_v1/scripts'
KEY='I2-Drawer-J35-Wrist-E03-5-20261217'
B3='B3-Drawer-J35-Wrist-E03-5-20261214'
NAMES=['runner.py','catalog.py','desktop.py','i2_wrist_policy.py','profiles.json']
PRESETS=['i2_start_pose.py','joint_control_window.py']
PROOF='verified-'+KEY+'.json'
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None
def write(f,v):f.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def replace(path,a,b):
    s=path.read_text()
    assert s.count(a)==1,(path.name,a,s.count(a))
    path.write_text(s.replace(a,b))
def params():
    cache=I/'cache'
    meta=read(cache/'metadata.json')
    cfg=read(S/'profiles.json')[B3].copy()
    # Keep the Pika dispatch and real-frame recovery from B3. I2 learns the entire second pick.
    for key in ('e03_retry15','residual_sha256','retry_reference_close_mm'):
        cfg.pop(key,None)
    paths=[I/x for x in ('variants/J/weights/ema_035.pt','JP0/weights/ema_010.pt','post/delay/ema_003.pt','wrist/wrist.npz')]
    assert {q.name:sha(q) for q in paths}==read(I/'evaluation.json')['sha256']==read(I/'final_check.log')['hashes']
    train=[e for e in meta['episodes'] if e['split']=='train']
    assert len(train)==50
    q=np.load(cache/'state.npy')[[e['start'] for e in train]].astype(float)
    q[:,:6]=np.rad2deg(q[:,:6])
    ranges=np.stack([q.min(0),q.max(0)],axis=1).tolist()
    dur=math.ceil(max(e['stop']-e['start'] for e in train)/cfg['fps'])
    def spec(path,e):
        return dict(checkpoint=os.path.relpath(path,T),sha256=sha(path),epoch=e,updates=321*e)
    h=spec(paths[2],3)
    frozen=read(I/'variants/J/preflight.json')['protocol']['frozen']
    sources={}
    for file in ('train5.py','motion.py','stages.py','b1train.py','visual.py',*frozen):
        f=I/'code'/file
        if not f.exists():
            f=next(I.parent/folder/'code'/file for folder in ('i1_ode_v3_bc_20261207','i1_train50_ode_eef_abcd_20261208') if (I.parent/folder/'code'/file).exists())
        if file in frozen:assert sha(f)==frozen[file]
        sources[os.path.relpath(f,I)]=sha(f)
    assert sha(S/'wrist_approach/visual.py')==sha(I/'code/visual.py')
    cfg.update(task='I2',label='拉开抽屉，放入木块，关上抽屉',version='J35 腕图对位 + E03 · 5/55 mm',
               predictor='i2_wrist',duration=dur,recorded_start_range=ranges,dataset=os.path.relpath(cache,T),
               metadata_sha256=sha(cache/'metadata.json'),manifest=sha(cache/'preflight.json'),model_sha256=frozen['model.py'],
               staged=dict(variant='OBS',front=spec(paths[0],35),post=dict(**spec(paths[1],10),post_head=h,prior_close_occupancy=[1,8,24,48])),
               inference_sources=sources,wrist_file=os.path.relpath(paths[3],T),wrist_sha256=sha(paths[3]),**h)
    assert 'start_range' not in cfg and (cfg['gripper_transport'],cfg['gripper_close_mm'],cfg['gripper_open_mm'])==('pika_usb17',5,55)
    return cfg
def build():
    profiles=read(S/'profiles.json')
    assert KEY not in profiles
    meta=dict(nprofiles=len(profiles),before={n:sha(S/n) for n in NAMES+[PROOF]},manual={n:sha(M/n) for n in PRESETS})
    assert all(x is None for x in [meta['before'][PROOF],meta['before']['i2_wrist_policy.py'],meta['manual']['i2_start_pose.py']])
    stage=Path(tempfile.mkdtemp(dir=T,prefix='.i2-j35-'))
    meta['stage']=stage.name
    shutil.copytree(S,stage,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(D/'i2_wrist_policy.py',stage/'i2_wrist_policy.py')
    profiles[KEY]=params()
    write(stage/'profiles.json',profiles)
    r=stage/'runner.py'
    replace(r,'def load_policy(profile):','''def load_policy(profile):
    if profile.get('predictor') == 'i2_wrist':
        from i2_wrist_policy import I2Predictor
        return I2Predictor(profile)''')
    replace(r,'PROFILES.get(task, {}).get("task") == "B3"','PROFILES.get(task, {}).get("task") in ("B3", "I2")')
    replace(r,"profile['task'] in ('I1', 'B3')","profile['task'] in ('I1', 'B3', 'I2')")
    replace(r,'("b3_state5", "mlr_ifa10")','("b3_state5", "mlr_ifa10", "i2_wrist")')
    replace(stage/'catalog.py',"profile.get('task') == 'B3'","profile.get('task') in ('B3', 'I2')")
    replace(stage/'desktop.py',"self.profile.get('task') == 'B3'","self.profile.get('task') in ('B3', 'I2')")
    preset=D/'scripts'
    preset.mkdir(exist_ok=True)
    chosen=read(D/'selection.json')['selected']
    (preset/'i2_start_pose.py').write_text('"""I2 six-axis preset in SDK millidegrees."""\nI2_DENSE_START_MDEG = '+repr(tuple(chosen['target_mdeg']))+'\n')
    j=preset/'joint_control_window.py'
    shutil.copy2(M/j.name,j)
    line='from scripts.b3_start_pose import B3_DENSE_START_MDEG'
    replace(j,line,line+'\nfrom scripts.i2_start_pose import I2_DENSE_START_MDEG')
    anchor='        button_layout.addWidget(self.b3_start_button, 4, 0)'
    replace(j,anchor,anchor+'''

        self.i2_start_button = QPushButton("I2 密集起姿复位 (1%)", self)
        self.i2_start_button.clicked.connect(self.move_to_i2_start)
        button_layout.addWidget(self.i2_start_button, 5, 0)''')
    start='    def move_to_start(self, joints_mdeg, name):'
    replace(j,start,'''    def move_to_i2_start(self):
        self.move_to_start(I2_DENSE_START_MDEG, "I2 密集起姿")

'''+start)
    meta.update(candidate={n:sha(stage/n) for n in NAMES},buttons={n:sha(preset/n) for n in PRESETS})
    diff=[]
    for folder,live,names in [(stage,S,NAMES),(preset,M,PRESETS)]:
        for n in names:
            if n.endswith('.py'):compile((folder/n).read_bytes(),n,'exec')
            if (live/n).exists() and n.endswith('.py'):
                diff+=difflib.unified_diff((live/n).read_text().splitlines(True),(folder/n).read_text().splitlines(True),'a/'+n,'b/'+n,n=1)
    (D/'changes.patch').write_text(''.join(diff))
    write(D/'build.json',meta)
    print(stage.name,profiles[KEY]['duration'],profiles[KEY]['recorded_start_range'])
if __name__=='__main__':build()
