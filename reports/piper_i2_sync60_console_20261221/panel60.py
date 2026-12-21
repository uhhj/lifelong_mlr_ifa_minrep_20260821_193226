"""Select the I2 menu. The preview argument opens the standard read-only view."""
from duration60 import D,NEW
from stage import *
ROOT=D
import tkinter as tk

def verify(s,action):
    sys.path.insert(0,str(s))
    import catalog
    from desktop import Console
    assert catalog.HERE==s
    root=tk.Tk()
    root.withdraw()
    ui=Console(root)
    # Only size the selector in this launch so adjacent Steady profiles are distinguishable.
    ui.version.configure(width=87 if root.winfo_screenwidth()>=1280 else 40)
    selections=[]
    for k in (M7,E1,E100,REF,STEADY,SUSTAIN,PREVIOUS,PARENT_ID,JOINTVIEW,PARENT4,OLD,ID):
        p=ui.profiles[k]
        title=p['task']+' '+p['label']
        assert title in ui.task['values']
        assert len([t for t in ui.task['values'] if t.split()[0]=='I2'])==1
        ui.task.set(title)
        ui.choose_task()
        ui.model.set(p['family'])
        ui.choose_model()
        assert ui.choices[p['version']]==k
        ui.version.set(p['version'])
        ui.selected()
        root.update_idletasks()
        assert ui.key==k and ui.profile==p and ui.verified and ui.mode=='idle'
        assert ui.link is None and ui.proc is None and ui.manual is None
        assert str(ui.buttons['preview']['state'])=='normal' and str(ui.buttons['start']['state'])=='disabled'
        assert all(word in ui.detail.get() for word in ('0x17','把手 5 mm','木块 30 mm','55 mm 张开',('60.0 秒' if k==ID else '30.0 秒'),p['sha256'][:12]))
        assert '参考' in ui.table.heading('range')['text']
        assert not catalog.outside_start([0.]*7,p)
        if k!=M7:assert '增量第 '+str(p['epoch'])+' 轮' in ui.detail.get()
        selections.append(dict(id=k,version=p['version'],detail=ui.detail.get(),verified=ui.verified))
    assert ui.version.get()==NEW and ui.profile==dict(check_base(s),duration=60,version=NEW)
    assert len(ui.choices)==11
    result=dict(count=len(ui.profiles),selected=ui.key,mode=ui.mode,verified=ui.verified,choices=selections,
                preview_available=True,linked=False,hardware_commands=0)
    if action in ('idle','preview'):
        root.deiconify()
        root.update_idletasks()
        root.lift()
        print(json.dumps(dict(**result,visible=bool(root.winfo_viewable()),window=root.winfo_id()),ensure_ascii=False),flush=True)
        if action=='preview':
            import time
            t0=time.monotonic()
            def snapshot():
                elapsed=time.monotonic()-t0
                with (ROOT/'panel_private.jsonl').open('a')as f:
                    f.write(json.dumps(dict(mode=ui.mode,ready=ui.ready,button=str(ui.buttons['start']['state']),
                        key=ui.key,mono_ns=time.monotonic_ns(),elapsed=round(elapsed,3),
                        status=ui.status.get(),log=ui.directory.name if ui.directory else None),ensure_ascii=False)+'\n')
                if ui.mode=='preview' and elapsed<120:root.after(250,snapshot)
            ui.preview()
            root.after(250,snapshot)
        root.mainloop()
    else:
        assert action in ('stage','installed')
        root.destroy()
        name=ROOT/('menus_'+action+'.json')
        if not name.exists():record(name,result)
        assert read(name)==result
        print('PASS',action,result['count'],result['selected'],result['mode'])
if __name__=='__main__':verify(Path(sys.argv[1]).resolve(),sys.argv[2])
