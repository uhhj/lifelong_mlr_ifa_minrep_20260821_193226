"""Check both selector entries and optionally leave the normal console idle on D."""
import json
from pathlib import Path
import sys
import tkinter as tk

here = Path(sys.argv[1]).resolve().parent
sys.path[:0] = [str(here), sys.argv[2]]
from desktop import Console

root = tk.Tk()
root.withdraw()
app = Console(root)
app.task.set(next(x for x in app.task['values'] if x.startswith('I1 ')))
app.choose_task()
app.model.set('ODE')
app.choose_model()
entries = {}
for label, key in app.choices.items():
    app.version.set(label)
    app.selected()
    assert app.key == key and app.verified and app.proc is None and app.mode == 'idle'
    assert str(app.buttons['preview']['state']) == 'normal'
    entries[app.profile['group']] = label
assert list(entries) == ['D','A','C','B']
app.version.set(entries['D'])
app.selected()
root.title('PiPER 策略测试台 · I1 Train50 · CAN 六轴 / USB 0x17')
if '--show' in sys.argv:
    root.deiconify()
    root.update_idletasks()
    root.lift()
print(json.dumps(dict(entries=entries, selected=app.key, mode=app.mode, preview_available=True)), flush=True)
if '--show' in sys.argv:
    root.mainloop()
else:
    root.destroy()
