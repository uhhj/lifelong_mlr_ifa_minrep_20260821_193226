"""Build an isolated copy of the installed policy console."""
import json,hashlib,shutil,sys,difflib,os
from pathlib import Path
KEY="I2-Drawer-J35-E03-M4-5-20261217"
OLD="I2-Drawer-J35-E03-M3-5-20261217"
B=Path(__file__).resolve().parent
W=B.parent
MODULE="i2_release_m4.py"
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
    z=W/'release_m4_20261217/window'
    chosen=read(z/'m4_selection.json')
    assert chosen['params']==[1.,.8,1.]
    hashes={"heads.pt":"3a0763335870ac59db1d8b6eedf4ca745b90974d8b80423f5493f8cfacbfdb55","contact.pt":"d58dca3f80cafda08dde9a7e5e95bef4d522650ee8b93fd7c0b8b0e5ce59fdaf","normal.npz":"6724762c808ca63a7c13b2b4705197125e905e396cddf93e8a2a9f0653813238"}
    weights=B/'weights'
    weights.mkdir()
    for n,h in hashes.items():
        shutil.copy2(z/n,weights/n)
        assert sha(weights/n)==h
    shutil.copy2(B/'reference.npz',weights/'reference.npz')
    hashes['reference.npz']=sha(weights/'reference.npz')
    row=dict(table[OLD], version="M4 放块释放 + 把手夹空恢复 · J35/E03 · 5/55 mm · 23 s",
             duration=23,release_m4=dict(path=os.path.relpath(weights,s.parent),
                                      params=chosen['params'],sha256=hashes))
    table[KEY]=row
    shutil.copytree(s,view,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(B/MODULE,view/MODULE)
    write(view/'profiles.json',table)
    before=(s/'runner.py').read_text()
    line="    if profile.get('predictor') == 'i2_wrist':\n"
    assert before.count(line)==1
    after=before.replace(line,line+"""        if 'release_m4' in profile:
            from i2_release_m4 import M4Predictor
            return M4Predictor(profile)
""")
    (view/'runner.py').write_text(after)
    (B/'runner.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/runner.py','b/runner.py',n=2)))
    for name in [MODULE,'runner.py']:
        compile((view/name).read_bytes(),name,'exec')
    src={name:sha(s/name) for name in ['profiles.json','runner.py','i2_cube_m3.py','i2_aligned_a0.py','pika_usb17.py','i2_wrist_policy.py','i1_policy.py','desktop.py','bus.py']}
    write(B/'original.json',src)
    write(B/'candidate.json',{name:sha(view/name)for name in [MODULE,'runner.py','profiles.json']})
    print(KEY,len(table))
if __name__=='__main__':
    build(*[Path(x).resolve() for x in sys.argv[1:]])
