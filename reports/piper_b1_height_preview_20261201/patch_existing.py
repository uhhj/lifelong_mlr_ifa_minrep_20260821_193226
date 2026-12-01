"""Build the additive B1 height-preview patch against the verified console snapshot."""

from pathlib import Path


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one console insertion point: {before[:100]!r}")
    return text.replace(before, after, 1)


def patch_runner(text):
    edits = [
        ("def infer(link, task, capture_dir):", "def infer(link, task, capture_dir, height_only=False):"),
        ("    model = load_policy(PROFILES[task])\n", """    model = load_policy(PROFILES[task])
    height_observer = None
    if height_only:
        if task != B1_WRIST_GRIP:
            raise ValueError('相对高度只读预览需要 B1 腕部纠偏权重')
        from b1_height_preview import HeightObserver
        height_observer = HeightObserver(PROFILES[task]['sha256'])
"""),
        ("        infer_loop(link,cameras,model,archive,fixed_grip)",
         """        height_workers = None
        if height_observer is not None:
            from concurrent.futures import ThreadPoolExecutor
            height_workers = clean.enter_context(ThreadPoolExecutor(max_workers=2))
        infer_loop(link,cameras,model,archive,fixed_grip,height_observer,height_workers)"""),
        ("def infer_loop(link,cameras,model,archive,fixed_grip=False):",
         "def infer_loop(link,cameras,model,archive,fixed_grip=False,height_observer=None,height_workers=None):"),
        ("        if archive:\n            pixels=prepare([f[\"image\"] for f in pair])",
         """        height_jobs = None
        if height_observer is not None and query['mode_at_query'] == 'preview':
            height_jobs = (height_workers.submit(height_observer.edge_data, pair[1]['image']),
                           height_workers.submit(height_observer.visible_face, pair[1]['image']))
        if archive:
            pixels=prepare([f["image"] for f in pair])"""),
        ("        send(link,dict(op=\"predict\",stamp=stamp,q=q,p=pred,full=len(model.history)==8,**refs))",
         """            if height_jobs is not None:
                waiting_ns = time.monotonic_ns()
                prepared_height = tuple(job.result() for job in height_jobs)
                refs['height_observation'] = height_observer.update(
                    stamp, pair[1]['image'], q, transform, refs['tip_xyz_mm'], model.visual,
                    prepared_height)
                refs['height_observation']['post_prediction_ms'] = (time.monotonic_ns()-waiting_ns)/1e6
        send(link,dict(op="predict",stamp=stamp,q=q,p=pred,full=len(model.history)==8,**refs))"""),
        ("def guard(ui, task, python):", """def guard(ui, task, python, height_only=False):
    if height_only and task != B1_WRIST_GRIP:
        raise ValueError('相对高度只读预览需要 B1 腕部纠偏权重')"""),
        ("        session=Session(state,arm,log,now,b3_tracking=True,profile=profile)",
         """        height_preview = None
        if height_only:
            from b1_height_preview import PreviewGate
            height_preview = PreviewGate(log, FRESH_NS)
        session=Session(state,arm,log,now,b3_tracking=True,profile=profile)"""),
        ("        header[\"policy\"]=profile", """        header["policy"]=profile
        if height_only:
            header["b1_relative_height_preview_only"] = True"""),
        ("            if capture_dir: args.extend([\"--capture-dir\",str(capture_dir)])",
         """            if capture_dir: args.extend(["--capture-dir",str(capture_dir)])
            if height_only: args.append("--height-preview")"""),
        ('''                    if cmd=="beat": session.beat=now
                    elif cmd=="start_clicked" and not state.active:''',
         '''                    if height_only and cmd in ("start_clicked", "start", "confirm"):
                        reject_start("B1 相对高度会话仅记录虚拟收爪")
                    elif cmd=="beat": session.beat=now
                    elif cmd=="start_clicked" and not state.active:'''),
        ('''                    elif msg["op"]=="predict":
                        session.prediction(msg,time.monotonic_ns())
                        if confirmed_at and session.latest and msg["stamp"]>=confirmed_at:''',
         '''                    elif msg["op"]=="predict":
                        received_ns = time.monotonic_ns()
                        height_row = None
                        if height_preview is not None:
                            height_row = height_preview.observe(msg, received_ns, session.requested, session.last_sample)
                        session.prediction(msg, received_ns)
                        if not height_only and confirmed_at and session.latest and msg["stamp"]>=confirmed_at:'''),
        ('''                            send(ui,dict(pred=msg["p"],q=msg["q"],ready=False,text="等待连续 8 次有效预测（每次采样到判定须在 100 ms 内）"))''',
         '''                            waiting = dict(pred=msg["p"],q=msg["q"],ready=False,
                                           text="等待连续 8 次有效预测（每次采样到判定须在 100 ms 内）")
                            if height_row is not None:
                                waiting["channels"] = height_preview.display(height_row)
                            send(ui,waiting)'''),
        ("                            send(ui,display)",
         """                            if height_row is not None:
                                display.update(ready=False, text="B1 相对高度只读预览")
                                display["channels"] += "　" + height_preview.display(height_row)
                            send(ui,display)"""),
        ('''    parser.add_argument("--capture-dir",type=Path)''', '''    parser.add_argument("--capture-dir",type=Path)
    parser.add_argument("--height-preview",action="store_true")'''),
        ("            if args.role==\"infer\": infer(link,args.task,args.capture_dir)\n            else: guard(link,args.task,args.python)",
         "            if args.role==\"infer\": infer(link,args.task,args.capture_dir,args.height_preview)\n            else: guard(link,args.task,args.python,args.height_preview)"),
    ]
    for before, after in edits:
        text = replace_once(text, before, after)
    return text


def patch_desktop(text):
    edits = [
        ("        self.ready=self.closing=False\n", "        self.ready=self.closing=self.height_only=False\n"),
        ("[('preview','只读预览',self.preview),('start','现场执行一轮',self.begin),",
         "[('preview','只读预览',self.preview),('height','B1 相对高度只读',lambda:self.preview(height_only=True)),\n                             ('start','现场执行一轮',self.begin),"),
        ("        allowed=dict(preview=idle and self.verified,start=self.mode=='preview' and self.ready,stop=self.mode in",
         """        allowed=dict(preview=idle and self.verified,
                     height=idle and self.verified and self.key=='B1-ode50-wrist-20261127',
                     start=self.mode=='preview' and self.ready and not self.height_only,stop=self.mode in"""),
        ("    def preview(self):\n        if self.proc or self.manual is not None or not self.verified: return",
         """    def preview(self, height_only=False):
        if self.proc or self.manual is not None or not self.verified: return
        if height_only and self.key != 'B1-ode50-wrist-20261127': return"""),
        ('''                self.proc=subprocess.Popen([sdk_python,'-B',str(HERE/'runner.py'),'guard',
                    str(b.fileno()),self.key],pass_fds=(b.fileno(),))''',
         '''                args=[sdk_python,'-B',str(HERE/'runner.py'),'guard',str(b.fileno()),self.key]
                if height_only: args.append('--height-preview')
                self.proc=subprocess.Popen(args,pass_fds=(b.fileno(),))'''),
        ("        self.mode='preview'\n        self.ready=False\n        self.directory=self.last_image=None",
         "        self.mode='preview'\n        self.ready=False\n        self.height_only=height_only\n        self.directory=self.last_image=None"),
        ("        if self.mode!='preview' or not self.ready: return",
         "        if self.mode!='preview' or not self.ready or self.height_only: return"),
    ]
    for before, after in edits:
        text = replace_once(text, before, after)
    return text


def build(snapshot, target):
    for name, patch in (("runner.py", patch_runner), ("desktop.py", patch_desktop)):
        source = patch((snapshot / name).read_text(encoding="utf8"))
        compile(source, name, "exec")
        (target / name).write_text(source, encoding="utf8", newline="\n")
