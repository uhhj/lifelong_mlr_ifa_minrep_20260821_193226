"""Simulate the installed camera-to-UI path with local arrays and a memory sink."""
import io,time
from concurrent.futures import ThreadPoolExecutor
from replay import *
import i1_schedule,cv2

class Finished(Exception):pass
def check(epoch):
    p=runner.PROFILES[KEYS[epoch]]
    model=runner.load_policy(p)
    cache=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
    windows=np.load(INC/'windows.npz')['I2_val']
    rgb=np.load(cache/'images.npy',mmap_mode='r')
    state=np.load(cache/'state.npy',mmap_mode='r')
    w=windows[next(i for i,v in enumerate(windows) if max(v)<len(rgb) and np.all(np.diff(v)==1))]
    stamps=(time.monotonic_ns()+np.arange(-8,0)*33333333).tolist()
    rows=state[w].tolist()
    cams=[]
    for c in [0,1]:
        frames=[]
        for seq,j in enumerate(w):
            # Upsampling is solely a check on array size and BGR transport.
            image=cv2.resize(rgb[j,c].transpose(1,2,0)[:,:,::-1],(640,480))
            frames.append(dict(sequence=seq+1,image=image,host_monotonic_ns=stamps[seq],
                               read_started_monotonic_ns=stamps[seq]))
        cams.append(NS(frames=lambda x=frames:x))
    feedback=dict(q=rows[-1],state_rows=rows,execution=0,state_feedback_ns=stamps,
                  feedback_ns=stamps[-1],mode_at_query='preview')
    packets=[]
    def send(link,msg):
        packets.append(json.loads(json.dumps(msg,allow_nan=False)))
        if msg['op']=='predict':raise Finished()
        assert msg['window_stamps']==stamps
    index=io.StringIO()
    with ThreadPoolExecutor(1) as writer:
        out=i1_schedule.WindowArchive(NS(root=None,index=index,writer=writer))
        try:
            with patch.object(i1_schedule,'_store',return_value={}),patch.object(runner,'send',send),\
                 patch.object(runner,'receive',return_value=feedback):
                runner.infer_loop(None,cams,model,out,i1_native=True)
        except Finished:pass
        finally:out.close()
    assert len(packets)==2
    rec=json.loads(index.getvalue())
    assert rec['history']==stamps and rec['plan']['incremental_epoch']==epoch
    msg=packets[-1]
    assert msg['full'] and len(msg['p'])==7
    sess=runner.Session(NS(active=False),None,lambda a:None,0,b3_tracking=True,profile=p)
    sess.requested=stamps[-1]
    row=sess.prediction(msg,time.monotonic_ns())
    assert row['pika_target_mm'] in [5,30,55] and not row.get('sent') and not row.get('pika_write_sent')
    assert msg['i1_plan']['m6_stage']==rec['plan']['m6_stage']
    frames=np.stack([model.prepare_views([c.frames()[i]['image'] for c in cams]) for i in range(8)])
    times=[]
    for _ in range(64):
        tick=time.perf_counter()
        model.predict_window(frames,feedback,stamps,[(i,i) for i in range(1,9)])
        times.append(1000*(time.perf_counter()-tick))
    result=dict(latency_ms=np.percentile(times,[50,95,100]).round(3).tolist(),epoch=epoch,frames=len(rec['history']),cameras=2,outputs=len(msg['p']),hardware_commands=0,
                duration=p['duration'],goal_mm=row['pika_target_mm'])
    print(result)
    write(B/f'smoke{epoch}.json',result)
if __name__=='__main__':check(int(sys.argv[2]))
