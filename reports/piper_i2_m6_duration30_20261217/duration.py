"""Change the I2 M6 duration and label only. Keep the original replay proof intact."""
import json,sys,hashlib,subprocess,shutil,os,tempfile
from pathlib import Path
from panel30 import KEY,OLD
here=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def run(station):
    conf=station/'profiles.json'
    prev=json.loads(conf.read_bytes())
    before=sha(conf)
    assert prev[KEY]['duration']==23 and prev[KEY]['version'].endswith('23 s')
    profiles=dict(prev)
    profiles[KEY]=dict(prev[KEY],duration=30,version=prev[KEY]['version'][:-4]+'30 s')
    backup=here/'profiles.before.json'
    assert not backup.exists()
    shutil.copy2(conf,backup)
    def replace(source):
        with tempfile.NamedTemporaryFile(dir=station,delete=False)as fd:
            dest=Path(fd.name)
        shutil.copy2(source,dest)
        os.replace(dest,conf)
    test=here/'profiles.after.json'
    write(test,profiles)
    shutil.copymode(conf,test)
    assert before==sha(conf)==sha(backup)
    replace(test)
    try:
        actual=json.loads(conf.read_bytes())
        assert actual==profiles
        changed=[k for k in actual if actual[k]!=prev[k]]
        assert changed==[KEY]
        delta={k:[v,actual[KEY][k]] for k,v in prev[KEY].items() if actual[KEY][k]!=v}
        assert set(delta)=={'duration','version'}
        def call(script):
            return json.loads(subprocess.check_output([sys.executable,'-B',str(here/script),str(station)]))
        timer=call('timer.py')
        panel=call('panel30.py')
        assert panel['mode']=='idle' and panel['key']==KEY and timer==dict(m6=30,m5=23)
        result=dict(key=KEY,changes=delta,profiles=len(actual),before=before,after=sha(conf),timer=timer,panel=panel)
        write(here/'verified.json',result)
        print(json.dumps(result,ensure_ascii=False))
    except Exception:
        if sha(conf)==sha(test):replace(backup)
        raise
if __name__=='__main__':run(Path(sys.argv[1]))
