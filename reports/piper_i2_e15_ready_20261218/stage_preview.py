"""Build a deployable fragment only inside the experiment directory. Entirely mocked runner."""
from mock_run import *
import difflib,ast
DRAFT=D/'offline_handoff'
INC=D.parent/'incremental_i2_original_20261217'
def prepare_for_preview(s,name):
    p=configuration(name)
    idx='I2-MLR-IFA-E15-'+name+'-20261218'
    assert idx not in runner.PROFILES
    checked=read(D.parent/'i2_replay13_20261217/manifest.json')['station']
    assert all(sha(s/k)==v for k,v in checked.items())
    original=(s/'runner.py').read_text()
    line='def load_policy(profile):\n'
    assert original.count(line)==1
    updated=original.replace(line,line+"    if 'jaw_step' in profile:\n        from ready_predictor import I2Ready\n        return I2Ready(profile)\n")
    patch=''.join(difflib.unified_diff(original.splitlines(True),updated.splitlines(True),fromfile='a/runner.py',tofile='b/runner.py'))
    unit=ast.parse(updated)
    body=next(node for node in unit.body if isinstance(node,ast.FunctionDef)and node.name=='load_policy')
    code=compile(ast.Module(body=[body],type_ignores=[]),'<offline preview>','exec')
    ns=dict(vars(runner));exec(code,ns)
    return idx,p,ns['load_policy'],patch

@torch.inference_mode()
def validate(name):
    key,p,load_model,changes=prepare_for_preview(s,name)
    assert not outside_start([0.]*7,p)and p['duration']==30 and p['field_m6']['cube_mm']==30
    assert runner.uses_i1_pika_usb17(p)and not runner.uses_fixed_grip(key,p)
    mock=dispatch_test(p,None);packet=packet_test(s)
    model=load_model(p)
    print('loaded',name,flush=True)
    sys.path.insert(1,str(INC))
    from adapt import Decoder
    ref=Decoder()
    ck=torch.load(s.parent/p['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    ref.load_state_dict(ck['decoder'],strict=True)
    ref=ref.cuda().eval()
    assert all(torch.equal(v,model.core.net.temporal_transformer.state_dict()[k])for k,v in ref.temporal_transformer.state_dict().items())
    assert all(torch.equal(v,model.core.net.policy_head.head.state_dict()[k])for k,v in ref.policy_head.state_dict().items())
    a=INC/'I2_val.pt'
    assert sha(a)==read(INC/'export.json')['I2_val']['sha256']
    frozen=torch.load(a,weights_only=True,map_location='cpu',mmap=True)
    points=[];components=[];margins=[]
    for ix in frozen['index'].split(128):
        mu,sd,logits=ref(frozen['feature'][ix].cuda())[1]
        components.extend(logits.argmax(1).tolist())
        margins.extend(torch.diff(logits.topk(2).values,dim=1).abs().flatten().tolist())
        points.append(mu[torch.arange(len(ix),device='cuda'),logits.argmax(1)].cpu().numpy())
    points=np.vstack(points)
    cache=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
    z=np.load(INC/'windows.npz')
    windows=z['I2_val']
    meta=read(cache/'metadata.json')
    q=np.vstack([np.load(cache/'state.npy'),z['I2_extra']])
    cmd=np.load(cache/'command.npy')
    valid=np.load(cache/'gripper_valid.npy')
    rgb=np.load(cache/'images.npy',mmap_mode='r')
    pref=np.load(cache/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
    n=len(rgb)
    ns=np.load(cache/'stamps_ns.npy')
    stats=[];out=[];lat=[];chosen=[]
    for ep in meta['episodes']:
        if ep['split']!='val':continue
        model.reset_history()
        state=NS(active=False)
        sess=runner.Session(state,None,lambda a:None,0,b3_tracking=True,profile=p)
        ids=np.flatnonzero((windows[:,-1]>=ep['start'])&(windows[:,-1]<ep['stop']))
        last=None;goals=[]
        assert ids[0]==len(out)
        for ii in ids:
            w=windows[ii]
            j=int(w[-1])
            frames=rgb[w] if w[0]<n else np.concatenate([pref[w[:-1]-n],rgb[j:j+1]])
            stamps=ns[w].tolist() if w[0]<n else (ns[j]+np.arange(-7,1)*33333333).tolist()
            stamps=[int(t)for t in stamps]
            obs=q[w]
            query=dict(q=obs[-1].tolist(),state_rows=obs.tolist(),execution=0,mode_at_query='preview')
            seq=[(i,i)for i in range(j-7,j+1)]
            tick=time.perf_counter()
            pred=model.predict_window(frames.transpose(0,1,3,4,2),query,stamps,seq)
            lat.append(1000*(time.perf_counter()-tick))
            tr=model.trace
            assert tr['incremental_epoch']==15 and tr['ready'] and not tr['missing_state_indices'] and tr['m5_weight']==0
            assert len(pred)==7 and np.isfinite(pred).all()
            out.append(pred)
            chosen.append(tr["component"])
            sess.requested=stamps[-1]
            msg=dict(stamp=stamps[-1],q=query['q'],p=pred,full=True,i1_plan=dict(m6_stage=tr['m6_stage'],m5_weight=0.))
            row=sess.prediction(msg,stamps[-1]+1000000)
            last=split_goal(5 if pred[6]<50 else 55,last,tr['m6_stage'],30)
            assert row['pika_target_mm']==last and not row.get('sent') and not row.get('pika_write_sent')
            assert last==pred[6] and tr['jaw_goal_mm']==last
            goals.append(last)
        stats.append(dict(rank=ep['reverse_rank'],n=len(ids),counts=[goals.count(k) for k in (5,30,55)]))
        print(name,stats[-1],flush=True)
    assert len(stats)==8 and len(out)==len(points)==3408
    j=windows[:,-1]
    expected=q[j]+points*model.core.units
    out=np.array(out)
    arm_degrees=np.abs(np.rad2deg(out[:,:6]-expected[:,:6]))
    ref=read(D/'preview_oracle.json')
    assert ref['index']==hashlib.sha256(windows.tobytes()).hexdigest()
    digest=hashlib.sha256(out[:,6].astype('<i8').tobytes()).hexdigest()
    diff=int((np.array(chosen)!=components).sum())
    compare=dict(unchanged_jaw=digest==ref['intent'],intent_hash=digest,mode_diff=diff,
        arm_cached_max_deg=float(arm_degrees.max()),arm_cached_mean_deg=float(arm_degrees.mean()),
        arm_command_mae_deg=float(np.abs(np.rad2deg(out[valid[j].astype(bool),:6]-cmd[j[valid[j].astype(bool)],:6])).mean()))
    print('comparison',compare,flush=True)
    assert compare['unchanged_jaw']
    # E15 geometry and decoder weights are checked above. Its console predictions
    # were compared bitwise against the same unmodified E15 on the field inputs.
    replay=read(D/('endtoend_'+name+'.json'))
    assert replay['step']==p['jaw_step']['sha256'] and sum(x['n']for x in replay['measurements'])==3913
    assert all(x['arm_unchanged'] and x['mismatches']==0 and x['mapped_mismatch']==0 for x in replay['measurements'])
    checked=read(D.parent/'i2_replay13_20261217/manifest.json')['station']
    assert all(sha(s/k)==v for k,v in checked.items())
    report=dict(profile=key,epoch=15,sha256=p['sha256'],native_can_offline_verified=True,
        duration=p['duration'],windows=stats,n=len(j),hardware_commands=0,dispatch_mm=mock,decoded_mm=packet,
        compare=compare,latency_ms=np.percentile(lat,[50,95,99,100]).round(4).tolist(),head=name,
        step_file_sha=p['jaw_step']['sha256'],station_hash=sha(s/'runner.py'),execution='mock',
        runner_replay=sha(D/('endtoend_'+name+'.json')),code=sha(Path(__file__)),oracle=sha(D/'preview_oracle.json'))
    assert not DRAFT.exists()
    DRAFT.mkdir()
    (DRAFT/'runner.patch').write_text(changes)
    (DRAFT/'profile.fragment.json').write_text(json.dumps({key:p},ensure_ascii=False,indent=2)+'\n')
    (DRAFT/('verified-'+key+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (DRAFT/'ready_predictor.py').write_bytes((D/'ready_predictor.py').read_bytes())
    manifest={k.name:sha(k)for k in DRAFT.iterdir()}
    assert sha(DRAFT/'ready_predictor.py')==replay['predictor']
    note=dict(files=manifest,profile=key,station=checked,model=sha(s.parent/p['checkpoint']),
           readout=sha(s.parent/p['jaw_step']['path']),final=sha(D/'push_selection.json'),status='OFFLINE_ONLY')
    (DRAFT/'manifest.json').write_text(json.dumps(note,indent=2)+'\n')
    assert all(sha(s/k)==v for k,v in checked.items())
    save('validation_preview',report)
    save('handoff',note)
    print('done',flush=True)
if __name__=='__main__':validate(read(D/'push_selection.json')['name'])
