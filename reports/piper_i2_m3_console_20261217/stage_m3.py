"""Build an isolated copy of the installed policy console."""
import json,hashlib,shutil,sys,difflib,os
from pathlib import Path
KEY="I2-Drawer-J35-E03-M3-5-20261217"
OLD="I2-Drawer-J35-E03-Aligned-A0-5-20261217"
B=Path(__file__).resolve().parent
W=B.parent
MODULE="i2_cube_m3.py"
PROOF="verified-"+KEY+".json"
def read(path):
    return json.loads(path.read_bytes())
def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def build(s,view):
    assert s.parent==view.parent and s!=view
    assert sha(W/'aligned.npz')=='e57d21cd0a2e3f468ade3023f259a146277232043d616bd515762f7ec04b96d6'
    selection=read(W/'aligned_selection.json')
    assert selection['best']=='a0' and selection['params']==[1.6,.45,.65,.6]
    table=read(s/'profiles.json')
    assert KEY not in table and not (s/MODULE).exists()
    z=W/'cube_transition_20261217/final_replay'
    chosen=read(z/'selected.json')
    assert chosen['name']=='m3' and chosen['params']==[.53,.62,.65]
    hashes={"heads.pt":"283125861e17fb84b8b2b59c367ed866f87e22be122866433ba33f62c7eebd44","norm.npz":"4a0e2c33ac03215d41b77d28377c0c22cad30f06a27272184e3ebc3178939a4e"}
    weights=B/'weights'
    weights.mkdir()
    for n,h in hashes.items():
        shutil.copy2(z/n,weights/n)
        assert sha(weights/n)==h
    row=dict(table[OLD], version="M3 木块纠偏 + 夹空回位 · J35/E03 · 5/55 mm · 23 s",
             duration=23,cube_m3=dict(path=os.path.relpath(weights,s.parent),
                                      params=chosen['params'],sha256=hashes))
    table[KEY]=row
    shutil.copytree(s,view,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(B/MODULE,view/MODULE)
    write(view/'profiles.json',table)
    before=(s/'runner.py').read_text()
    line="    if profile.get('predictor') == 'i2_wrist':\n"
    assert before.count(line)==1
    after=before.replace(line,line+"""        if 'cube_m3' in profile:
            from i2_cube_m3 import M3Predictor
            return M3Predictor(profile)
""")
    (view/'runner.py').write_text(after)
    (B/'runner.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/runner.py','b/runner.py',n=2)))
    for name in [MODULE,'runner.py']:
        compile((view/name).read_bytes(),name,'exec')
    src={name:sha(s/name) for name in ['profiles.json','runner.py','i2_aligned_a0.py','i2_wrist_policy.py','i1_policy.py','desktop.py','bus.py']}
    write(B/'original.json',src)
    write(B/'candidate.json',{name:sha(view/name)for name in [MODULE,'runner.py','profiles.json']})
    print(KEY,len(table))
if __name__=='__main__':
    build(*[Path(x).resolve() for x in sys.argv[1:]])
