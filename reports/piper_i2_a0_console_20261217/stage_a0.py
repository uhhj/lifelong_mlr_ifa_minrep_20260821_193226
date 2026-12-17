"""Build an isolated copy of the installed policy console."""
import json,hashlib,shutil,sys,difflib,os
from pathlib import Path
KEY="I2-Drawer-J35-E03-Aligned-A0-5-20261217"
OLD="I2-Drawer-J35-Wrist-E03-5-20261217"
B=Path(__file__).resolve().parent
W=B.parent
MODULE="i2_aligned_a0.py"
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
    row=dict(table[OLD], version="A0 腕图纠偏 + 连续交接 · J35/E03 · 5/55 mm",
             aligned_a0=dict(path=os.path.relpath(W/'aligned.npz',s.parent),params=selection['params'],
                             sha256=sha(W/'aligned.npz')))
    table[KEY]=row
    shutil.copytree(s,view,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(B/MODULE,view/MODULE)
    write(view/'profiles.json',table)
    before=(s/'runner.py').read_text()
    line="    if profile.get('predictor') == 'i2_wrist':\n"
    assert before.count(line)==1
    after=before.replace(line,line+"""        if 'aligned_a0' in profile:
            from i2_aligned_a0 import AlignedPredictor
            return AlignedPredictor(profile)
""")
    (view/'runner.py').write_text(after)
    (B/'runner.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/runner.py','b/runner.py',n=2)))
    for name in [MODULE,'runner.py']:
        compile((view/name).read_bytes(),name,'exec')
    src={name:sha(s/name) for name in ['profiles.json','runner.py','i2_wrist_policy.py','i1_policy.py','desktop.py','bus.py']}
    write(B/'original.json',src)
    write(B/'candidate.json',{name:sha(view/name)for name in [MODULE,'runner.py','profiles.json']})
    print(KEY,len(table))
if __name__=='__main__':
    build(*[Path(x).resolve() for x in sys.argv[1:]])
