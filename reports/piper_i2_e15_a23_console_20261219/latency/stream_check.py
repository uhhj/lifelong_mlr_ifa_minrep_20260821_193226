"""Wall-clock playback of archived camera timing. Synthetic scheduling test, no robot or live sensors."""
from pathlib import Path
from bisect import bisect_right, bisect_left
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import patch
import hashlib, json, sys, time, collections
import numpy as np, torch, cv2

here = Path(__file__).resolve().parent
initial = here.parent/'i2_e15_a23_console_20261219'
station = Path(sys.argv[1]).resolve()
old_path = Path(sys.argv[2]).resolve()
site = Path(sys.argv[3]).resolve()
sys.path[:0] = [str(station), str(initial)]
import i1_schedule as windows
import runner
from compare_preview import load
from preview_recheck import KEY, rows, pct, sha, read

def encoded(root, stamp, pair, rgb, rematched):
    """Exercise the normal two image encodings. Do not write any scenes."""
    scene = np.concatenate([f['image'] for f in pair], axis=1)
    bgr = cv2.cvtColor(np.concatenate(rgb, axis=1), cv2.COLOR_RGB2BGR)
    ok, _ = cv2.imencode('.png', bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    success, _ = cv2.imencode('.jpg', scene, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok and success
    return dict(scene='memory',model='memory')


class Sink:
    def write(self, s):return len(s)


class Timing:
    def __init__(self):
        folder = site.with_suffix('')
        self.state = {}
        self.pixels = {}
        self.timelines = []
        self.frames = []
        self.hashes = {}
        self.roles = ('external', 'wrist')
        for camera in self.roles:
            fn = folder/('camera_timing_'+camera+'.jsonl')
            self.hashes[camera] = sha(fn)
            frames = [x for x in rows(fn) if x.get('kind')=='frame' and 429<=x['sequence']<=949]
            assert len(frames)==521 and all(x['sequence']==429+i for i,x in enumerate(frames))
            self.frames.append(frames)
            self.timelines.append([x['host_monotonic_ns'] for x in frames])
        saved = rows(folder/'inputs.jsonl')
        for x in saved:
            if x['plan']['ready']:
                for stamp, state in zip(x['history'], x['plan']['state_rows']):
                    self.state[stamp] = state
            for pair in x['window']:
                needed = []
                for view,name in enumerate(self.roles):
                    r = pair['cameras'][name]
                    i = r['sequence']-429
                    if not 0<=i<521:continue
                    dest = self.frames[view][i]
                    assert dest['host_monotonic_ns']==r['host_monotonic_ns']
                    if 'image' not in dest:needed.append((view,dest))
                if not needed:continue
                model = cv2.cvtColor(cv2.imread(str(folder/pair['images']['model'])),cv2.COLOR_BGR2RGB)
                rgb = np.hsplit(model,2)
                scene = np.hsplit(cv2.imread(str(folder/pair['images']['scene'])),2)
                for view,dest in needed:
                    dest['image'] = np.ascontiguousarray(scene[view])
                    self.pixels[id(dest['image'])] = np.ascontiguousarray(rgb[view])
        assert len(self.pixels)==1042
        self.available = sorted(self.state)
        logs = rows(site)
        self.confirms = [x['mono_ns'] for x in logs if x['event']=='start_confirmed']
        assert len(self.confirms)==3
        pred = next(x for x in logs if x['event']=='prediction' and x['stamp']>=self.confirms[-1])
        reject = next(x for x in logs if x['event']=='start_rejected' and x['mono_ns']>=self.confirms[-1])
        self.extra = reject['mono_ns']-pred['mono_ns']
        self.begin = self.confirms[0]-2_000_000_000
        self.stop = self.confirms[-1]+1_400_000_000
        assert self.begin>max(t[8] for t in self.timelines)
        assert self.stop<min(t[-1] for t in self.timelines)

    def sample(self, stamp):
        # The timing file has no CAN records for some new camera pairings.
        # Use the most recent recorded state for CPU/GPU cost only.
        t = self.available[bisect_right(self.available,stamp)-1]
        assert t<=stamp
        return self.state[t],stamp-t

    def source(self,t,previous):
        groups=[]
        for frames,when in zip(self.frames,self.timelines):
            k = bisect_right(when,t)
            groups.append(frames[max(0,k-24):k])
        return windows.latest_window(groups,previous)

    def play(self,model,label,delay):
        def prepare(pair):
            model.prepare_views(pair)  # include resizing; then use the exact archived model inputs
            return np.stack([self.pixels[id(x)] for x in pair])
        proxy = NS(prepare_views=prepare)
        timing=[]
        def infer(*a):
            tick = time.monotonic_ns()
            result = model.predict_window(*a)
            timing.append((time.monotonic_ns()-tick)/1.e6)
            proxy.trace=model.trace
            return result
        proxy.predict_window=infer
        model.reset_history()
        session = runner.Session(NS(active=False),None,lambda a:None,0,b3_tracking=True,profile=runner.PROFILES[KEY])
        previous = (0,0)
        outputs=[]
        gaps=[]
        short=0
        goals=collections.Counter()
        with ThreadPoolExecutor(1) as writer, patch.object(windows,'_store',encoded):
            archive = windows.WindowArchive(NS(root=None,index=Sink(),writer=writer))
            offset = time.monotonic_ns()-self.begin
            try:
                while time.monotonic_ns()-offset < self.stop:
                    window=self.source(time.monotonic_ns()-offset,previous)
                    if not window:
                        time.sleep(.002)
                        continue
                    previous=windows.seq_of(window[-1])
                    times=list(map(windows.stamp_of,window))
                    stamp=times[-1]
                    states,sub=zip(*[self.sample(t) for t in times])
                    gaps.extend(sub)
                    query=dict(q=states[-1],feedback_ns=stamp,execution=0,mode_at_query='preview',
                               state_rows=list(states))
                    if delay:time.sleep(delay*.001)
                    prediction,_=archive.predict(proxy,window,query)
                    if not model.trace['ready']:
                        short+=1
                        continue
                    msg=dict(stamp=stamp,q=query['q'],p=prediction,full=True,
                             i1_plan=dict(m6_stage=model.trace['m6_stage'],m5_weight=0.))
                    msg=json.loads(json.dumps(msg,allow_nan=False))
                    now=time.monotonic_ns()-offset
                    session.requested=stamp
                    row=session.prediction(msg,now)
                    assert row['mode']=='preview' and not row.get('sent') and not row.get('pika_write_sent')
                    outputs.append((stamp,now))
                    goals[row['pika_target_mm']]+=1
            finally:archive.close()
        stamps=[t[0] for t in outputs]
        assert all(b>a for a,b in zip(stamps,stamps[1:]))
        def estimate(t):
            stamp,now=outputs[bisect_left(stamps,t)]
            return [round(x/1e6,4) for x in (stamp-t,now-stamp,now-t,now-t+self.extra)]
        trials=[estimate(t) for t in self.confirms]
        # Sweep click phase, independent of the three actual clicks.
        grid=range(self.begin+1_000_000_000,self.stop-500_000_000,1_000_000)
        distribution=[estimate(t)[-1] for t in grid]
        return dict(policy=label,added_ms=delay,windows=len(outputs),short=short,
                    state_rows=len(gaps),substituted=sum(v>0 for v in gaps),
                    largest_past_state_gap_ms=round(max(gaps)/1e6,4),
                    goals=[goals[k] for k in (5,30,55)],predictor_ms=pct(timing),
                    frame_to_receive_ms=pct([(b-a)/1e6 for a,b in outputs]),trials=trials,
                    click_grid_ms=pct(distribution),grid_n=len(grid),
                    estimated_in_time=sum(x<150 for x in distribution),
                    estimated_original_clicks=sum(x[-1]<150 for x in trials))


def main(name):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    assert sha(old_path)==read(here/'stage.json')['previous']
    assert sha(station/'ready_predictor.py')==read(here/'stage.json')['new']
    source=Timing()
    print('archived camera segments checked',len(source.pixels),flush=True)
    before=load(old_path)
    after=runner.load_policy(runner.PROFILES[KEY])
    assert before.name==after.name=='A23'
    print('models ready',flush=True)
    experiments=[]
    for d,labels in [(0,('old','new')),(20,('new','old')),(0,('new','old'))]:
        for label in labels:
            run=source.play(before if label=='old' else after,label,d)
            print(label,d,run['windows'],run['trials'],run['click_grid_ms'],flush=True)
            experiments.append(run)
    doc=dict(source=sha(Path(__file__)),site=sha(site),profile=KEY,cameras=source.hashes,
             old=sha(old_path),new=sha(station/'ready_predictor.py'),hardware_commands=0,
             quantiles=[0,50,95,99,100],original_check_allowance_ms=round(source.extra/1e6,4),
             deadline_ms=150,segment_ms=round((source.stop-source.begin)/1e6,4),
             trial_columns=['wait_for_selected_frame_ms','image_to_receive_ms',
                            'confirm_to_receive_ms','including_check_allowance_ms'],
             timing_only=True,runs=experiments)
    with (here/(name+'.json')).open('x') as f:
        f.write(json.dumps(doc,allow_nan=False,indent=2)+'\n')
    print('done',flush=True)


if __name__=='__main__':main(sys.argv[4])
