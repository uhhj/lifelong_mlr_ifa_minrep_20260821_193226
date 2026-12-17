"""Load the same task list in a withdrawn widget and check the label path."""
import ast,json,sys,tkinter as tk
from tkinter import ttk
from pathlib import Path
src=Path(sys.argv[1])
tree=ast.parse(src.read_text())
tasks=next(ast.literal_eval(n.value)for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='TASKS')
root=tk.Tk();root.withdraw()
widget=ttk.Combobox(root,values=[f'{k}　{v}'for k,v in tasks.items()],state='readonly',width=36)
widget.current(list(tasks).index('I3'))
task=widget.get().split()[0]
assert task=='I3' and tasks[task]=='从中间盘子夹起杯子，放入右边盘子'
assert tasks['I2']=='拉开抽屉，放入木块，关上抽屉'
print(json.dumps(dict(option=widget.get(),task=task,description=tasks[task],count=len(tasks)),ensure_ascii=False))
root.destroy()
