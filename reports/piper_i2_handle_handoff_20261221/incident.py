"""Static wire-format reconstruction, not a device write. Historical signals only."""
from provenance import *
import ast,struct,itertools,subprocess
def codebook():
    src=(S/'pika_usb17.py').read_text()
    ns={}
    for a in ast.parse(src).body:
        if not isinstance(a,ast.Assign) or not isinstance(a.targets[0],ast.Name):continue
        key=a.targets[0].id
        if key in ('CLOSE_MM','OPEN_MM'):ns[key]=ast.literal_eval(a.value)
        if key=='POSITION':
            table={}
            for k,v in zip(a.value.keys,a.value.values):
                mm=ns[k.id]if isinstance(k,ast.Name)else ast.literal_eval(k)
                assert ast.unparse(v.func)=='struct.pack'
                packet=struct.pack(*[ast.literal_eval(arg)for arg in v.args])
                cmd,rad,end=struct.unpack('<Bf2s',packet)
                assert cmd==23 and end==b'\r\n' and len(packet)==7
                table[mm]=rad
    module=ast.parse((S/'pika17_guard/boundary.py').read_text())
    fun=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='width')
    env={'math':math}
    exec(compile(ast.Module(body=[fun],type_ignores=[]),'kinematic_relation','exec'),env)
    assert max(abs(env['width'](r)-mm)for mm,r in table.items())<.02
    assert 'os.write(self.fd, packet) != len(packet)'in src
    return table,env['width']
def main():
    table,width=codebook()
    p,d=record(0);data=rows(p)
    sent=[a for a in data if a.get('sent')]
    initial=next(a for a in data if a['event']=='start')
    t=initial['mono_ns'];actual=np.asarray(read(d/'pika_motor_history.json')['rows'],dtype='d')
    assert len(sent)==43 and all(a['pika_target_mm']==a['sent'][-1]==a['p'][-1]==55 for a in sent)
    write,=[a['pika_17_dispatch'] for a in sent if a['pika_write_sent']]
    assert write['intent_mm']==write['sent_mm']==55 and 'STOP'in data[-1]['detail']
    w=write['usb_written_ns']
    pre=actual[(actual[:,0]>=t)&(actual[:,0]<w)]
    v=actual[actual[:,0]>=w];rad=v[:,2];ts=(v[:,0]-w)*1e-9
    k=np.flatnonzero(rad>pre[-1,2]+1e-4)[0]
    z=np.c_[ts[k:],np.ones(len(ts)-k)]
    slope,intercept=np.linalg.lstsq(z,rad[k:],rcond=None)[0]
    err=rad[k:]-(slope*ts[k:]+intercept)
    assert max(abs(width(q)-mm)for mm,q in v[:,1:3])<1.e-6
    assert v[-1,1]>100 and v[0,1]>55 and table[55]<pre[-1,2]
    runs=[];starts=[]
    for h in sorted(R.glob('*/pika_motor_history.json')):
        if h.parent.name[:15]>KEYS[2]:continue
        a=read(h)['rows']
        if not a:continue
        longest=max((len(list(y)) for flag,y in itertools.groupby(a,lambda r:r[1]>75.) if flag),default=0)
        runs.append(longest)
        f=h.parent.with_suffix('.jsonl')
        if not f.is_file():continue
        root=rows(f);m=[x for x in root if x.get('sent')]
        if not m or m[0].get('pika_target_mm')!=55:continue
        x=[u for u in m if u['mono_ns']<m[0]['mono_ns']+1.40e9 and u.get('pika_target_mm')==55]
        if len(x)<15:continue
        starts.append([float(x[0]['measured_at_send'][6]),max(a['measured_at_send'][6] for a in x)])
    ui=(W.parent/'official_ui_teleop_v1/piper_ui.py').read_text()
    assert 'PIKA_CLOSE_MM = 30'in ui and 'PIKA_OPEN_MM = 70'in ui
    kern=subprocess.run(['journalctl','--no-pager','-k','--since','2026-12-21 14:47:25','--until','2026-12-21 14:47:42'],text=True,capture_output=True)
    lines=[l for l in kern.stdout.splitlines() if any(q in l.lower()for q in ('ttyusb','ttyacm','ch341','usb disconnect','usbserial'))]
    u=dict(utc=stamp(),station=station(),model_windows=len(sent),host_position_writes=1,requested_mm=55,
        proxy_max_selectable_mm=max(table),manual_choices=[30,70],proxy_source=sha(S/'pika_usb17.py'),
        reconstructed_mm=width(table[55]),reconstructed_rad=table[55],pre_position_rad=pre[-1,2],observed_final_rad=rad[-1],
        start_ms=(w-t)*1e-6,displacement_onset_after_write_ms=ts[k]*1e3,
        first_plus_1mm_ms=ts[np.argmax(v[:,1]>v[0,1]+1)]*1e3,
        observed_range_mm=v[[0,-1],1],sensor_rows=len(v),min_max_status=np.unique(v[:,5]),voltage_range=[v[:,6].min(),v[:,6].max()],
        driver_temp_range=[v[:,8].min(),v[:,8].max()],current_median_mA=float(np.median(v[k:,4])),median_speed=float(np.median(v[k:,3])),
        fitted_speed=slope,r_squared=1-np.var(err)/np.var(rad[k:]),falling_steps=int(sum(np.diff(rad)<-1e-4)),
        interval_gt75=len(v[v[:,1]>75]),historical_counts=Counter(map(str,runs)),records=len(runs),
        same_initial_55=len([u for u,a in starts if 54<=u<=56]),init_55_over75=sum(54<=u<=56 and a>75 for u,a in starts),
        journal_match_count=len(lines)if not kern.returncode else None,
        other_client_writes='not archived',raw_wire_bytes='not archived',device_ack='not archived',stop_reply=True)
    save('incident',u);print(json.dumps(u,default=js))
if __name__=='__main__':main()