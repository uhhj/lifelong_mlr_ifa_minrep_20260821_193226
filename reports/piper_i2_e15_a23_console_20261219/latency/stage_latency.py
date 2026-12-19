"""Offline stage for the I2 E15 A23 inference-only update."""
from pathlib import Path
import sys, shutil
D = Path(__file__).resolve().parent
INITIAL = D.parent/'i2_e15_a23_console_20261219'
sys.path.insert(0, str(INITIAL))
from stage_a23 import ID, check_base, digest, read, record, all_hash

NAME = 'ready_predictor.py'


def expected():
    doc = read(INITIAL/'deployment.json')
    baseline = {**read(INITIAL/'before.json'), **doc['registry']['hashes']}
    assert doc['profile']==ID and doc['hardware_commands']==0
    return baseline


def stage(s, v):
    assert __debug__ and not v.exists() and s.parent == v.parent == D.parent.parent
    assert v.name == '.stage_i2_e15_a23_latency_20261220'
    current = expected()
    assert current == all_hash(s)
    assert check_base(s)==read(s/'profiles.json')[ID]
    assert not any(q.is_symlink() for q in s.rglob('*'))
    assert [k for k,z in read(s/'profiles.json').items() if 'jaw_step' in z]==[ID]
    compile((D/NAME).read_text(),NAME,'exec')
    shutil.copytree(s,v,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(D/NAME,v/NAME)
    new = digest(v/NAME)
    assert new==digest(D/NAME)!=current[NAME]
    assert all_hash(s)==current and all_hash(v)=={**current,NAME:new}
    record(D/'stage.json',dict(profile=ID,source=digest(Path(__file__)),previous=current[NAME],
              new=new,unchanged=len(current)-1,runner=current['runner.py'],
              profiles=current['profiles.json'],desktop=current['desktop.py']))
    print('PASS isolated stage',len(current)-1,new)


if __name__=='__main__':
    stage(*[Path(p).resolve() for p in sys.argv[1:]])
