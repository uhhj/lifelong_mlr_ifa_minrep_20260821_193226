"""Open the installed console idle, checking all three labels before showing L15."""
import json
from pathlib import Path
import sys
import tkinter as tk

station, work = map(Path, sys.argv[1:3])
sys.path.insert(0, str(station))
from desktop import Console

root = tk.Tk()
root.withdraw()
app = Console(root)
entries = json.loads((work/"setup.json").read_text())
selected = []
for label in ["J35","K15","L15"]:
    key=entries[label]["key"]
    p=app.profiles[key]
    app.task.set(f"{p['task']} {p['label']}")
    app.choose_task()
    app.model.set(p["family"])
    app.choose_model()
    assert app.choices[p["version"]] == key
    app.version.set(p["version"])
    app.selected()
    root.update_idletasks()
    assert app.key == key and app.verified and app.mode=="idle" and app.proc is None
    assert not app.buttons["preview"].instate(["disabled"])
    assert app.buttons["start"].instate(["disabled"])
    assert "0x17" in app.detail.get()
    selected.append(dict(version=app.version.get(),preview_enabled=True,detail=app.detail.get()))
if "--show" in sys.argv:
    root.deiconify()
    root.update()
print(json.dumps(dict(options=selected,selected=app.key,mode=app.mode,shown=bool(root.winfo_viewable())),ensure_ascii=False),flush=True)
if "--show" in sys.argv:
    root.mainloop()
else:
    root.destroy()
