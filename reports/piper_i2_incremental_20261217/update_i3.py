"""Only change the I3 string used by the recorder, keeping earlier episodes intact."""
from pathlib import Path
import sys,json,hashlib,ast,os,tempfile,shutil,difflib
base=Path(__file__).resolve().parent
old='把木块放进中央红色精确放置区'
new='从中间盘子夹起杯子，放入右边盘子'
def tasks(txt):
    return next(ast.literal_eval(a.value) for a in ast.parse(txt).body if isinstance(a,ast.Assign)and getattr(a.targets[0],'id',None)=='TASKS')
def sha(v):return hashlib.sha256(v.encode()).hexdigest()
def main(path):
    before=path.read_text()
    tag=f"'I3': '{old}'"
    assert before.count(tag)==1
    after=before.replace(tag,f"'I3': '{new}'")
    compile(after,str(path),'exec')
    assert tasks(after)==dict(tasks(before),I3=new)
    assert 'description=TASKS[task]' in after and 'task_descriptions=TASKS[self.task]' in after
    assert 'instructions=json.dumps([TASKS[self.task]])' in after
    assert 'backend.TASKS.items()'in path.with_name('capture_panel.py').read_text()
    backup=base/'capture_before.py'
    assert not backup.exists()
    shutil.copy2(path,backup)
    (base/'changes.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/capture.py','b/capture.py',n=1)))
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        f.write(after)
    shutil.copymode(path,f.name)
    assert path.read_text()==before and not path.is_symlink()
    os.replace(f.name,path)
    assert path.read_text()==after
    print(json.dumps(dict(before=sha(before),after=sha(after),old=old,new=tasks(after)['I3'],other_unchanged=True),ensure_ascii=False))
if __name__=='__main__':main(Path(sys.argv[1]))
