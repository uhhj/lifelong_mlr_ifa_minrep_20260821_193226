"""Build the final isolated candidate after resolving a version collision in the draft.

Run from the experiment's packaging directory with the console source path as argument.
It reads the console, never writes to it, creates no GUI, and calls no hardware interfaces.
"""
from pathlib import Path
from types import SimpleNamespace
import sys, ast, difflib, json, hashlib, copy
P = Path(__file__).resolve().parent
D = P.parent
sys.path.insert(0, str(D))
import stage_preview as preview
from mock_run import read, sha, runner, s
from catalog import catalog

TARGET = P / 'deployment_candidate'
SOURCE = D / 'offline_handoff'
original = read(SOURCE / 'manifest.json')
key = original['profile']
version = 'E15 + A23 第13轮 · 把手5 / 木块30 / 开55 mm · 30 s'
fl = 'profile.fragment.json'
def profile_digest(p):
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()

def verify_source():
    assert s.resolve() != D.resolve()
    assert not TARGET.resolve().is_relative_to(s.resolve())
    assert not P.resolve().is_relative_to(s.resolve())
    assert original == read(D/'handoff.json')
    assert all(sha(SOURCE/k) == h for k,h in original['files'].items())
    assert all(sha(s/k)==h for k,h in original['station'].items())
    assert key not in runner.PROFILES and key not in catalog()
    assert not (s / 'ready_predictor.py').exists()
    assert not (s / ('verified-'+key+'.json')).exists()

def write_new(k, value):
    with (P/(k+'.json')).open('x', encoding='utf-8') as f:
        f.write(json.dumps(value, separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')

def build():
    verify_source()
    old = read(SOURCE/fl)[key]
    assert profile_digest(old)==read(D/'endtoend_A23.json')['profile_hash']
    entries = [p for p in catalog().values() if p['task']=='I2' and p['family']=='MLR+IFA']
    assert sorted(p['epoch'] for p in entries)==[1,100]
    assert len({p['label'] for p in entries})==1
    assert any(p['version']==old['version'] for p in entries)
    assert all(p['version']!=version for p in entries)
    new = dict(old,label=entries[0]['label'],version=version)
    assert {k for k in old if old[k]!=new[k]}=={'label','version'} and old.keys()==new.keys()
    if not TARGET.exists():
        # Reuse the identical isolated preview on the correctly named entry.
        preview.configuration = lambda name: copy.deepcopy(new)
        preview.DRAFT=TARGET
        preview.save=write_new
        preview.validate('A23')
    assert read(TARGET/fl)=={key:new}
    assert read(TARGET/'manifest.json')==read(P/'handoff.json')
    h=read(P/'handoff.json')
    assert set(h)==set(original) and all(h[k]==original[k] for k in h if k!='files')
    assert h['files'].keys()==original['files'].keys()
    assert all(sha(TARGET/k)==v for k,v in h['files'].items())
    assert all(h['files'][k]==original['files'][k] for k in ('runner.patch','ready_predictor.py'))
    assert sha(s.parent/new['checkpoint'])==h['model']
    assert sha(s.parent/new['jaw_step']['path'])==h['readout']
    proof=read(P/'validation_preview.json')
    assert read(TARGET/('verified-'+key+'.json'))==proof
    base=read(D/'validation_preview.json')
    assert all(proof[k]==base[k] for k in base if k not in ('latency_ms','compare'))
    assert proof['compare']['intent_hash']==base['compare']['intent_hash']
    assert proof['compare']['mode_diff']==0 and proof['compare']['unchanged_jaw']
    assert proof['hardware_commands']==0 and proof['n']==3408
    return old,new,h,proof

class Field(dict):
    def get(self):return self.value
    def set(self,value):self.value=value
    def current(self,i):self.set(self['values'][i])

class Evidence:
    def __truediv__(self,basename):
        assert Path(basename).name==basename and basename.startswith('verified-')
        return (TARGET if basename=='verified-'+key+'.json' else s)/basename

def ui_check(new):
    # Instantiate only these three pure menu callbacks with in-memory user-interface fields.
    ui=s/'desktop.py'
    tree=ast.parse(ui.read_text())
    cls=next(o for o in tree.body if isinstance(o,ast.ClassDef) and o.name=='Console')
    methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in
             ('choose_task','choose_model','selected')]
    assert len(methods)==3
    env=dict(HERE=Evidence(),json=json,pika_close_mm=runner.pika_close_mm,pika_open_mm=runner.pika_open_mm)
    exec(compile(ast.Module(body=methods,type_ignores=[]),'<offline menu>','exec'),env)
    Menu=type('Menu',(),{f.name:env[f.name] for f in methods})
    form=Menu()
    form.profiles={**catalog(),key:new}
    for a in ('task','model','version','detail','status'):setattr(form,a,Field())
    form.root=SimpleNamespace(title=lambda v:None)
    form.table=SimpleNamespace(heading=lambda *a,**k:None)
    form.rows=lambda *a:None
    form.controls=lambda:None
    labels={p['label'] for p in form.profiles.values() if p['task']=='I2'}
    assert labels=={new['label']}
    form.task.set('I2 '+new['label'])
    form.choose_task()
    assert 'MLR+IFA' in form.model['values']
    form.model.set('MLR+IFA')
    form.choose_model()
    assert len(form.choices)==3
    epochs=[]
    for k,p in form.profiles.items():
        if p['task']!='I2' or p['family']!='MLR+IFA':continue
        form.version.set(p['version'])
        form.selected()
        assert form.key==k and form.verified and form.profile==p
        epochs.append(p['epoch'])
        if k==key:
            assert 'A23' in form.version.get() and 'Pika USB 0x17' in form.detail.get()
            assert '5 mm' in form.detail.get() and '30 mm' in form.detail.get() and '55 mm' in form.detail.get()
            assert '增量第 15 轮' in form.detail.get() and '30.0' in form.detail.get()
    assert sorted(epochs)==[1,15,100]
    return sorted(epochs)

def source_check(p):
    text=(s/'runner.py').read_text()
    marker='def load_policy(profile):\n'
    patched=text.replace(marker,marker+"    if 'jaw_step' in profile:\n        from ready_predictor import I2Ready\n        return I2Ready(profile)\n")
    expected=''.join(difflib.unified_diff(text.splitlines(True),patched.splitlines(True),fromfile='a/runner.py',tofile='b/runner.py'))
    assert expected==(TARGET/'runner.patch').read_text() and text.count(marker)==1
    compile(patched,'<offline runner>','exec')
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='guard')
    # Evaluate exactly the profile and proof checks before the first ownership/device import.
    end=next(i for i,n in enumerate(node.body) if ast.unparse(n).startswith('sys.path.insert('))
    node.body=node.body[:end]
    calls={ast.unparse(n.func) for n in ast.walk(node) if isinstance(n,ast.Call)}
    assert 'json.loads' in calls and 'uses_i1_pika_usb17' in calls
    assert all(isinstance(n,(ast.If,ast.Assign)) for n in node.body)
    env={**vars(runner),'HERE':Evidence(),'PROFILES':{**catalog(),key:p}}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<proof only>','exec'),env)
    env['guard'](None,key,None)
    return True

if __name__=='__main__':
    assert __debug__
    old,new,h,proof=build()
    epochs=ui_check(new)
    valid=source_check(new)
    verify_source()
    trace={x:sha(s/x) for x in ('runner.py','desktop.py','catalog.py')}
    evidence=dict(profile=key,final_version=new['version'],changes=['label','version'],
                  draft_profile=profile_digest(old),candidate_profile=profile_digest(new),
                  source=sha(Path(__file__)),preview=sha(P/'validation_preview.json'),manifest=sha(P/'handoff.json'),
                  draft_manifest=sha(D/'handoff.json'),console_sources=trace,selectable_epochs=epochs,
                  task_labels=1,preview_verified=True,runner_evidence=valid,runner_patch_compiles=True,
                  station_unmodified=True,hardware_commands=0,offline=True)
    if not (P/'menu.json').exists():write_new('menu',evidence)
    assert read(P/'menu.json')==evidence
    print('PASS',epochs,'preview',proof['n'],'mock hardware only')
