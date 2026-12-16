"""Check task selectors using Tk without initiating a connection to any device."""
import json
from pathlib import Path
import sys
import tkinter as tk
from prepare_choices import TASKS, NEW, key as key_for


def exercise(console, show=False):
    sys.path.insert(0,str(console))
    from desktop import Console
    from catalog import HERE
    assert HERE == console
    win=tk.Tk()
    win.withdraw()
    ui=Console(win)
    rows=[]
    for task,ep in [(t,10) for t in TASKS]+[('B1',31),('I1',31),('B3',7),('B3',4)]+NEW[1:]+NEW[:1]:
        key=key_for(task,ep)
        p=ui.profiles[key]
        ui.task.set(f"{task} {p['label']}")
        ui.choose_task()
        assert 'MLR+IFA' in ui.model['values']
        ui.model.set('MLR+IFA')
        ui.choose_model()
        assert p['version'] in ui.version['values']
        ui.version.set(p['version'])
        ui.selected()
        assert ui.key==key and ui.verified and ui.profile['epoch']==ep
        assert f'MLR+IFA E{ep} ' in ui.detail.get()
        assert ui.profile['sha256'][:12] in ui.detail.get()
        _,small,large=TASKS[task]
        assert '0x17' in ui.detail.get() and f'{small} mm 收爪' in ui.detail.get()
        assert f'{large} mm 张开' in ui.detail.get()
        assert ui.proc is None and ui.link is None and ui.mode=='idle'
        assert str(ui.buttons['preview']['state'])=='normal'
        assert str(ui.buttons['start']['state'])=='disabled'
        rows.append(dict(profile=key,version=ui.version.get(),details=ui.detail.get()))
    print(json.dumps(rows,ensure_ascii=False),flush=True)
    if show:
        win.deiconify()
        win.mainloop()
    else:
        win.destroy()


if __name__=='__main__':
    exercise(Path(sys.argv[1]).resolve(),'--idle' in sys.argv)
