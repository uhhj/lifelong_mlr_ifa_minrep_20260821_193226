"""Check selector registration in an isolated Tk display without starting a worker."""

import json
from pathlib import Path
import sys
import tkinter as tk


def main():
    sys.path.insert(0, str(Path(sys.argv[1]).resolve(strict=True)))
    from desktop import Console

    root = tk.Tk()
    root.withdraw()
    try:
        app = Console(root)
        task = next(name for name in app.task['values'] if name.split()[0] == 'I1')
        app.task.set(task)
        app.choose_task()
        app.model.set('ODE')
        app.choose_model()
        variants = {}
        for key, version in app.choices.items():
            app.version.set(key)
            app.selected()
            assert app.key == version and app.verified and app.proc is None
            assert str(app.buttons['preview']['state']) == 'normal'
            assert str(app.buttons['start']['state']) == 'disabled'
            assert str(app.buttons['manual']['state']) == 'disabled'
            variants[version] = key
        assert set(variants) == {f'I1-ode50-{g}-20261207' for g in ('clean','noise','zero')}
        if '--show' in sys.argv[2:]:
            app.version.set(variants['I1-ode50-clean-20261207'])
            app.selected()
            root.title('PiPER 通用策略测试台 · I1 · 原生 CAN')
            root.deiconify()
            root.update_idletasks()
        print(json.dumps(dict(task=task,model='ODE',variants=variants,preview_available=True,execution_idle=True),
                         ensure_ascii=False), flush=True)
        if '--show' in sys.argv[2:]:
            root.mainloop()
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


if __name__ == '__main__':
    main()
