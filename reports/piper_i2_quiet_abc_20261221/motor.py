"""Check the position curve and command write times against the private raw motor stream.
Keep the raw values alongside the estimate. No synthetic motor feedback, retry or clamping.
"""
from field import *
from pika17_guard.boundary import width
from pika_usb17 import POSITION
import struct
class MotorAudit:
 def __init__(self):
    self.samples=[]
 def update(self,increment):
    for r in increment:
        if not self.samples or r[0]>self.samples[-1][0]:self.samples.append(tuple(r))
 def event(self,at):
    h=[r for r in self.samples if r[0]<=at]
    if not h:return None
    negative=[r for r in h if r[1]<0]
    return dict(samples=len(h),low=min(x[1]for x in h),position_min=min(x[2]for x in h),
       negative_count=len(negative),max_conversion_error=max(abs(r[1]-width(r[2]))for r in h),
       negative_status=sorted(set(r[5]for r in negative)),min_speed=min(x[3]for x in negative)if negative else None,
       rebound=max(x[3]for x in negative)if negative else None)
def check(p):
 a=[json.loads(l) for l in p.open()]
 start=next(r['mono_ns']for r in a if r['event']=='start')
 end=a[-1]['mono_ns']
 y=[r for r in a if r.get('sent')]
 windows=[]
 for j,v in enumerate(y):
    if not j or v['sent'][6]!=55 or y[j-1]['sent'][6]!=30:continue
    z=next((k for k in range(j,len(y))if y[k]['measured_at_send'][6]>=50),None)
    w=[h['pika_17_dispatch']['usb_written_ns']for h in y[j:z] if h.get('pika_write_sent')]
    windows.append(dict(close_width=v['measured_at_send'][6],requested_sec=(v['mono_ns']-start)*1e-9,
         response_sec=(y[z]['mono_ns']-w[0])*1e-9 if z else None,
         host_write_ms=(w[0]-v['mono_ns'])*1.e-6,repeat_ms=[(v-w[0])*1.e-6 for v in w[1:]],
         motor_current_median_ma=np.median([h['gripper_at_image']['current_ma']for h in y[j:z]])))
 data=c.read(p.with_suffix('')/'pika_motor_history.json')['rows']
 hist=MotorAudit()
 for j in range(0,len(data),11):hist.update(data[max(j-2,0):j+11])
 assert len(hist.samples)==len(data)
 item=hist.event(end)
 fault=next((v for v in a if v['event']=='pika_feedback_range'),None)
 if fault:
    item['trigger']=fault['width_mm']
    item['last_write_before_stop']=(fault['mono_ns']-next(r['pika_17_dispatch']['usb_written_ns']for r in y[::-1] if r['pika_write_sent']))*1e-9
    item['last_goal']=y[-1]['sent'][6]
    item['next_goal_unsent']=fault['prediction'][6]
 return dict(block_open=windows,motor=item)
if __name__=='__main__':
 ref=['192801','193412','193533','194226']
 old=[next(c.L.glob('20261221_'+k+'_*I2-*.jsonl'))for k in ref]
 x=[check(c.priv(i))for i in range(1,8)]
 v=[check(r)['block_open'][0]for r in old]
 write('motor',dict(sync=x,quiet=v))
 print('done')
