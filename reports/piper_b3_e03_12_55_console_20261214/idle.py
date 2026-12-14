"""Check both staged variants and select E03 12/55 mm in the installed desktop, leaving the window idle."""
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
entries={"entries":{v:dict(key=k,sha256=app.profiles[k]["sha256"]) for v,k in [("OBS35","B3-Drawer-J35-OBS35-20261213"),("E03","B3-Drawer-J35-OBS55-P0-E03-20261214"),("new","B3-Drawer-J35-OBS55-P0-E03-12-20261214"),("prior","B3-Drawer-J35-OBS55-P0-E03-15-20261214")]}}
selected = []
for variant in ["prior","new"]:
    item=entries["entries"][variant]
    key=item["key"]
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
    assert all(t in app.detail.get() for t in ["Pika USB 0x17",("12 mm 收爪" if variant=="new" else "15 mm 收爪"),"55 mm 张开",item["sha256"][:12]])
    selected.append(dict(version=app.version.get(),preview_enabled=True,detail=app.detail.get()))
if "--show" in sys.argv:
    root.deiconify()
    root.update()
print(json.dumps(dict(options=selected,selected=app.key,mode=app.mode,shown=bool(root.winfo_viewable())),ensure_ascii=False),flush=True)
if "--show" in sys.argv:
    root.mainloop()
else:
    root.destroy()
