"""Open the installed desktop on the validated B1 entry with its normal idle controls."""
import json
import sys
import tkinter as tk
from pathlib import Path


def main(station, key):
    sys.path.insert(0, str(station))
    from desktop import Console
    root = tk.Tk()
    root.withdraw()
    app = Console(root)
    profile = app.profiles[key]
    app.task.set(f"{profile['task']} {profile['label']}")
    app.choose_task()
    app.model.set(profile['family'])
    app.choose_model()
    app.version.set(profile['version'])
    app.selected()
    assert app.key == key and app.verified and app.mode == 'idle' and app.proc is None
    root.title('PiPER 策略测试台 · B1 D25 · CAN 六轴 / USB 0x17')
    root.deiconify()
    root.update_idletasks()
    print(json.dumps(dict(profile=app.key, mode=app.mode, title=root.title(),
                          version=app.version.get(), detail=app.detail.get(),
                          preview_button=str(app.buttons['preview']['state'])), ensure_ascii=False), flush=True)
    root.mainloop()


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(),sys.argv[2])
