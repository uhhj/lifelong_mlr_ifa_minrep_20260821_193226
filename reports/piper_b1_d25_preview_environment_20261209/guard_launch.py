"""Capture the deployed guard's worker invocation before any devices are opened."""
from pathlib import Path
from unittest.mock import patch
import json
import os
import sys
import tempfile

station,report=map(Path,sys.argv[1:3])
sys.path[:0]=[str(station),str(station.parent)]
import runner

class Captured(BaseException):pass

old='I1-Train50-D35-20261208'
key='B1-Train50-D25-20261209'
result={}
for target in (key,old):
    def capture(argv,**kwargs):
        env=kwargs['env']
        result[target]=dict(python=argv[0],worker_role=argv[3],worker_key=argv[5],runner=Path(argv[2]).name,
                worker_pythonpath=env.get('PYTHONPATH'),guard_pythonpath=os.environ.get('PYTHONPATH'),
                inherited_environment_preserved=all(env.get(k)==v for k,v in os.environ.items() if k!='PYTHONPATH'))
        assert result[target]['worker_role']=='infer'
        raise Captured
    with tempfile.TemporaryDirectory(dir=report.parent) as tmp:
        root=Path(tmp)
        with patch.object(runner,'SYNC',root),patch.object(runner,'WORK',root),patch.object(runner.subprocess,'Popen',capture):
            try:runner.guard(None,target,None)
            except Captured:pass
            else:raise RuntimeError('guard never prepared its worker')
report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
