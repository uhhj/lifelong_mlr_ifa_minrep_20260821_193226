"""Read only archived execution rows. Raw traces stay in private storage."""
from pathlib import Path
import base64,json,zlib,hashlib,datetime
SOURCES=["20261221_192801","20261221_193320","20261221_193412","20261221_193533","20261221_193634","20261221_193733","20261221_193858","20261221_193947","20261221_194057","20261221_194226","20261221_194449","20261221_194550","20261221_163302","20261221_164946","20261217_205040"]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(b)for b in p.open('rb')if b.strip()]
def extract(folder,stamp):
    p,=folder.glob(stamp+'_*I2-*.jsonl')
    d=p.with_suffix('');src=lines(p)
    assert src[-1]['event']=='end'
    start,=[j for j in src if j['event']=='start']
    sel=[x for x in src if x.get('sent')]
    db={x['stamp']:x for b in (d/'inputs.jsonl').open('rb') if b'"execute"'in b and (x:=json.loads(b)).get('mode_at_query')=='execute'}
    t0=start['mono_ns']
    wall=src[0]['wall_ns']+t0-src[0]['mono_ns']
    wall=datetime.datetime.fromtimestamp(wall/1.e9,datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='milliseconds')
    motor=d/'pika_motor_history.json'
    keys='quiet_step quiet_active quiet_prob quiet_parent_stage quiet_parent_goal quiet_class m6_stage jaw_logits jaw_source_mm jaw_goal_mm settle_weights settle_phase settle_loss settle_recent settle_hold pick4_model pick4_active pick4_step pick4_parent_goal pick4_parent_stage pick4_logits arm_model sustain_proposal pick4_parent_target pick4_wrist pick4_top pick4_blend pick4_was_closed handoff_mode handoff_model handoff_feedback_mm handoff_span_mm handoff_natural handoff_logits handoff_origin_mm handoff_motion handoff_parent_target point component'.split()
    rows=[]
    for j,r in enumerate(sel):
        u=db[r['stamp']];plan=u['plan']
        g=r['gripper_at_image']
        w=r.get('pika_17_dispatch',{})
        row={k:r[k] for k in ('q','p','sent','stamp','mono_ns','measured_at_send','measured_at_send_ns','pika_write_sent')}
        row.update(device=[[v['cameras'][role].get('device_frame_counter') for v in u['window']] for role in ('external','wrist')],plan={k:plan[k]for k in keys if k in plan},usb=w,grip=g,skew=u.get('skew_ns'),seq=[[v['cameras'][role]['sequence']for v in u['window']]for role in ('external','wrist')])
        for key in ('send_started_ns','send_finished_ns','m5_open_event','actuator_limit_delta','tracking_reductions','sent_ids'):
            row[key]=r.get(key)
        row.update(predicted_ns=u.get('predicted_ns'),state_times=plan.get('state_feedback_ns'),history=u['history'])
        rows.append(row)
    return dict(wall=wall,start=start,final=src[-1],policy=src[0]['task'],events=[u for u in src if u['event'] in ('pika_feedback_range','target_guard_fault')],
       rows=rows,n=len(rows),queries=len(db),profile=src[0].get('policy',{}),sha=digest(p),inputs=digest(d/'inputs.jsonl'),motor=read(motor)if motor.exists()else None,motor_hash=digest(motor)if motor.exists()else None)
def pack(folder):
    return base64.b64encode(zlib.compress(json.dumps([extract(folder,s)for s in SOURCES],separators=(',',':')).encode(),4)).decode()
