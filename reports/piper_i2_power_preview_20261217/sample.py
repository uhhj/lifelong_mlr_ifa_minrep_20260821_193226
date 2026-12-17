import json,time,sys,math,statistics,subprocess
from pathlib import Path
def stats():
 return [int((Path('/sys/class/net/can0/statistics')/n).read_text())for n in ['rx_packets','tx_packets','rx_errors','tx_errors']]
def cmd(*args):return subprocess.check_output(args,text=True)
def show(obj): print(json.dumps(obj,ensure_ascii=False))
logs=Path(sys.argv[1])
f=logs/'20261217_125041_3116233_I2-Drawer-J35-Wrist-E03-5-20261217.jsonl'
inp=f.with_suffix('')/'inputs.jsonl'
import math,statistics
def tailrows(file,n):
 a=cmd('tail','-n',str(n+1),str(file)).splitlines()
 return [json.loads(l)for l in a if l.endswith('}')]
def deg(x):return [round(math.degrees(y),2)for y in x[:6]]+[round(x[6],2)]
import socket,collections,struct
ids=collections.Counter()
seen={}
before=stats()
with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as bus:
 bus.bind(('can0',));bus.settimeout(.1)
 t=time.monotonic()
 while time.monotonic()-t<1.5:
  try:b=bus.recv(16)
  except socket.timeout:continue
  key=int.from_bytes(b[:4],'little')
  ids[key]+=1
  seen[key]=b[8:].hex()
after=stats()
a=tailrows(inp,301)[-300:]
r=tailrows(f,301)[-300:]
dt=[(y['predicted_ns']-y['stamp'])*1e-6 for y in a]
full=[y for y in a if y['plan']['ready']]
def pct(v):return [round(statistics.median(v),2),round(sorted(v)[int(.95*(len(v)-1))],2),round(max(v),2)]
def continuous(x):
 w=x['window']
 return len(w)==8 and w[-1]['stamp']==x['stamp'] and all(0<b['stamp']-a['stamp']<=50000000 and all(b['cameras'][k]['sequence']==a['cameras'][k]['sequence']+1 for k in ('external','wrist')) for a,b in zip(w,w[1:]))
q=deg(a[-1]['q'])
diff=[[math.degrees(b-c) for b,c in zip(y['p'][:6],y['q'][:6])]for y in full]
show(dict(local=cmd('date').strip(),log=f.name,age_ms=round((time.monotonic_ns()-a[-1]['stamp'])/1e6),counters=[x-y for x,y in zip(after,before)],can={hex(k):[ids[k],seen.get(k)]for k in [0x2a1,*range(0x261,0x267),*range(0x2a5,0x2a8)]},commands=sum(ids[k]for k in [*range(0x150,0x160),0x470,0x471]),n=len(a),full=len(full),continuous=sum(map(continuous,a)),missing=sum(bool(y['plan'].get('missing_state_indices'))for y in a),hz=round((len(a)-1)*1e9/(a[-1]['stamp']-a[0]['stamp']),2),delay_ms=pct(dt),skew_ms=pct([y['skew_ns']/1e6 for y in a]),modes=collections.Counter(y['mode_at_query'] for y in a),writes=sum(bool(y.get('sent')or y.get('pika_write_sent'))for y in r),q=q,stage=collections.Counter(y['plan']['policy_stage'] for y in full),grip=collections.Counter(y['p'][6]for y in full),max_deg=[round(max(abs(g)for g in z),2) for z in zip(*diff)],first_deg=[round(max(abs(g)for g in z),2) for z in zip(*[z for z,y in zip(diff,full)if y['plan']['recomputed']])],range_deg=[[round(min(z),2),round(max(z),2)]for z in zip(*[deg(y['q'])for y in a])]))
