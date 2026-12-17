"""Exercise task selection only. No devices are opened."""
import sys, json
import tkinter as tk
from pathlib import Path
from stage import KEYS,OLD
def verify(folder,show):
    sys.path.insert(0,str(folder))
    from desktop import Console
    import catalog
    assert catalog.HERE==folder
    root=tk.Tk()
    root.withdraw()
    ui=Console(root)
    selected=[]
    for key in (OLD,KEYS[100],KEYS[1]):
        p=ui.profiles[key]
        ui.task.set(p['task']+' '+p['label'])
        assert ui.task.get() in ui.task['values']
        ui.choose_task()
        assert p['family'] in ui.model['values']
        ui.model.set(p['family'])
        ui.choose_model()
        assert p['version'] in ui.version['values']
        ui.version.set(p['version'])
        ui.selected()
        root.update_idletasks()
        assert ui.verified and ui.key==key and ui.mode=='idle' and ui.link is None and ui.proc is None
        labels=['0x17','55 mm 张开',p['sha256'][:12]]
        labels+=['把手 5 mm','木块 30 mm']
        assert all(v in ui.detail.get() for v in labels)
        assert not catalog.outside_start([0.]*7,p)
        assert '参考' in ui.table.heading('range')['text']
        assert str(ui.buttons['preview']['state'])=='normal'
        assert str(ui.buttons['start']['state'])=='disabled'
        assert p['duration']==30 and '30.0 秒' in ui.detail.get()
        if key!=OLD:assert f"增量第 {p['epoch']} 轮" in ui.detail.get()
        selected.append(dict(task=ui.task.get(),family=ui.model.get(),key=ui.key,version=ui.version.get(),
                  detail=ui.detail.get(),verified=ui.verified,mode=ui.mode))
    print(json.dumps(dict(selected=selected,key=ui.key,count=len(ui.profiles),verified=ui.verified,mode=ui.mode),
                     ensure_ascii=False),flush=True)
    if show:
        root.deiconify()
        root.mainloop()
    else:
        root.destroy()
if __name__=='__main__':
    verify(Path(sys.argv[1]).resolve(),'--idle' in sys.argv)
