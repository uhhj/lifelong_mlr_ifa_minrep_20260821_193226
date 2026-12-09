"""Derive the B3 trainer from the existing B1 matched relative-action trainer."""
from pathlib import Path
import sys


def replace(text, old, new, count=1):
    if text.count(old)!=count:
        raise ValueError(f"Expected {count} matches, got {text.count(old)} for {old}")
    return text.replace(old,new)


def trainer(template):
    s=template.read_text(encoding="utf8")
    s=replace(s,'B1 image-only relative-tool ODE','B3 relative-tool ODE')
    s=replace(s,'import torch\n','import torch\n\nfrom b3state import MODE, TRAIN_GROUP, DETAILS, wire, augment_check\n')
    s=replace(s,'GROUPS = ("密集摆位", "多摆位", "纠偏")','GROUPS = ("第一批", "第二批")')
    s=replace(s,'"D"', 'TRAIN_GROUP', 13)
    s=replace(s,'task="B1", budget=', 'task="B3", observation_mode=MODE, observation_contract=DETAILS[MODE], budget=')
    s=replace(s,'("train",[20,17,13]),("val",[3,3,2]),("test",[3,3,2])', '("train",[24,26]),("val",[4,4]),("test",[4,4])')
    s=replace(s,'np.bincount(ds.group_index[jj], minlength=3)', 'np.bincount(ds.group_index[jj], minlength=len(GROUPS))')
    s=replace(s,'    E.G = importlib.import_module("eef4geo")\n','    E.G = importlib.import_module("eef4geo")\n    wire(E,T)\n')
    s=replace(s,'frozen = [T, E, E.M, E.G, V, graph, importlib.import_module("evaluate")]',
        'frozen = [T, E, E.M, E.G, V, graph, importlib.import_module("evaluate"), importlib.import_module("b3state")]')
    s=replace(s,'        ordinary_ids = T.epoch_order(self.starts["train"], epoch)',
        '        first_pass = T.epoch_order(self.starts["train"], epoch)\n'
        '        # If necessary, refill with a separately shuffled pass without crossing episode windows.\n'
        '        ordinary_ids = np.concatenate([first_pass, T.epoch_order(self.starts["train"], epoch+EPOCHS)])')
    s=replace(s,'        assert feedback_change==prior_change==0.',
        '        assert prior_change == 0.\n'
        '        assert feedback_change == 0. if MODE == "none" else feedback_change > 0.\n'
        '        augmented = augment_check(T,model,q,prev)')
    s=replace(s,'prior_max_change=prior_change, graph_max_difference=',
        'prior_max_change=prior_change, observation_augmentation=augmented, graph_max_difference=')
    return s


if __name__=="__main__":
    old, dest=map(Path,sys.argv[1:3])
    code=trainer(old)
    compile(code,str(dest),"exec")
    dest.write_text(code,encoding="utf8")
