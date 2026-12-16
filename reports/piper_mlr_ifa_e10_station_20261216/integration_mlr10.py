"""Offline console integration on archived camera frames. No buses, no device interfaces."""
from pathlib import Path
import json
import sys
import tempfile
import time
import cv2

from prepare_mlr10 import KEYS

panel=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(panel))
import runner
from capture import FrameArchive
from i1_schedule import WindowArchive

SAMPLES={"B1":"20261209_165116_2426286_B1-Train50-D25-20261209","I1":"20261208_225647_1849671_I1-Train50-D35-20261208","B3":"20261214_193550_1515536_B3-Drawer-J35-Wrist-E03-5-20261214"}


class Completed(Exception):
    pass


class Replay:
    def __init__(self, key, folder, rows):
        self.i=0
        self.folder=folder
        self.source={r['stamp']:r for r in rows}
        eligible=[r for r in rows if len(r['window'])==8 and r['mode_at_query']=='execute'
                  and all(x['stamp'] in self.source for x in r['window'])]
        self.items=[eligible[i*(len(eligible)-1)//7] for i in range(8)]
        self.writes=[]
        self.session=runner.Session(runner.I1PikaState(time.monotonic_ns()),None,self.writes.append,
                                    time.monotonic_ns(),b3_tracking=True,profile=runner.PROFILES[key])
        self.load()

    def load(self):
        self.frame_groups=[[],[]]
        for f in self.items[self.i]['window']:
            pair=cv2.imread(str(self.folder/f['images']['scene']))
            assert pair.shape==(480,1280,3)
            for j,role in enumerate(('external','wrist')):
                im=pair[:,640*j:640*(j+1)].copy()
                self.frame_groups[j].append(dict(f['cameras'][role],image=im))

    def sendall(self, data):
        obj=json.loads(data)
        item=self.items[self.i]
        assert obj['stamp']==item['stamp']
        if obj['op']=='query':
            assert obj['window_stamps']==item['history']
            self.session.requested=obj['stamp']
            return
        assert obj['op']=='predict' and obj['full'] and obj['q']==item['q']
        assert not self.session.state.active
        row=self.session.prediction(obj,time.monotonic_ns())
        assert row['mode']=='preview' and row['pika_target_mm']==runner.pika_binary_goal(
            self.session.profile,row['p'][6],row['q'][6])
        self.i+=1
        if self.i==len(self.items):
            raise Completed
        self.load()

    def recv(self, size):
        item=self.items[self.i]
        states=[self.source[t] for t in item['history']]
        answer=dict(q=item['q'],feedback_ns=item['feedback_ns'],mode_at_query='preview',
                    execution=0,previous_sent=None,previous_stamp=0,
                    state_rows=[r['q'] for r in states],state_feedback_ns=[r['feedback_ns'] for r in states])
        data=json.dumps(answer).encode()
        assert len(data)<size
        return data


class Images:
    def __init__(self, archive, idx):
        self.archive,self.idx=archive,idx

    def frames(self):
        return self.archive.frame_groups[self.idx]


def run():
    out={}
    cv2.setNumThreads(1)
    for task,key in KEYS.items():
        directory=panel.parent/'policy_runs'/SAMPLES[task]
        stream=Replay(key,directory,[json.loads(x) for x in (directory/'inputs.jsonl').read_text().splitlines()])
        model=runner.load_policy(runner.PROFILES[key])
        with tempfile.TemporaryDirectory() as temp:
            with FrameArchive(Path(temp)/'replay') as log:
                archive=WindowArchive(log)
                try:
                    runner.infer_loop(stream,[Images(stream,i) for i in (0,1)],model,archive,i1_native=True)
                except Completed:
                    pass
                finally:
                    archive.close()
            trace=[json.loads(x) for x in (Path(temp)/'replay'/'inputs.jsonl').read_text().splitlines()]
            assert len(trace)==len(stream.writes)==len(stream.items)==8
            for x,item in zip(trace,stream.items):
                assert x['history']==item['history'] and x['plan']['task']==task
                assert x['plan']['ready'] and not x['plan']['missing_state_indices']
            out[task]=dict(profile=key,recording=SAMPLES[task][:15],windows=len(trace),
                    feedback_rows=8*len(trace),goals_mm=sorted(set(x['pika_target_mm'] for x in stream.writes)),
                    preview_only=all(x['mode']=='preview' for x in stream.writes))
            print(json.dumps(out[task]),flush=True)
        del model
    Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    run()
