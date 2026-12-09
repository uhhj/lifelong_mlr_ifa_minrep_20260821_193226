"""B3 relative-tool ODE training using the frozen I1 D training loop."""
import argparse
import copy
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from b3state import MODE, TRAIN_GROUP, DETAILS, wire, augment_check

GROUPS = ("第一批", "第二批")
SLOTS_PER_EPOCH = 320 * 32 + 3
STEPS_PER_EPOCH = 321
EPOCHS = 50


def read(path):
    return json.loads(Path(path).read_bytes())


def initialize(i1_run, i1_train50):
    """Import the frozen I1 optimizer, sampling packer, model and coordinate decoder."""
    global T, E, V, graph
    roots = [Path(i1_train50).resolve() / "code", Path(i1_run).resolve() / "code"]
    sys.path[:0] = list(map(str, roots))
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    T = importlib.import_module("train")
    E = importlib.import_module("eef4train")
    V = importlib.import_module("train_v3")
    graph = importlib.import_module("train_graph_resume")
    E.T = T
    E.M = importlib.import_module("model")
    E.G = importlib.import_module("eef4geo")
    wire(E,T)
    for module, root in [(E, roots[0]), (E.G, roots[0]), (T, roots[1]), (E.M, roots[1]), (V, roots[1]), (graph, roots[1])]:
        assert Path(module.__file__).resolve().parent == root, module.__file__


class Dataset:
    """B1 cache adapter for the I1 v3 packer and matched fixed-budget sampler."""
    def __init__(self, root):
        self.root = Path(root)
        self.base = T.Cache(self.root)
        self.extra = np.load(self.root / "prefix.npy", mmap_mode="r")
        self.gap = np.load(self.root / "gap_after.npy")
        self.relative = np.load(self.root / "relative.npy", mmap_mode="r")
        self.first, self.length = {}, {}
        self.owner = np.full(len(self.state), -1, dtype=np.int32)
        entries = self.metadata["episodes"]
        startup = read(self.root / "startup.json")
        assert len(startup) == len(entries) == 66 and self.extra.shape == (66, 7, 2, 3, 144, 192)
        self.group_index = np.array([GROUPS.index(ep["group"]) for ep in entries], dtype=int)
        for j, (ep, st) in enumerate(zip(entries, startup)):
            assert (ep["episode_id"], ep["split"]) == (st["episode_id"], st["split"])
            a, b = ep["start"], ep["stop"]
            assert b > a and (j == 0 and a == 0 or j and a == entries[j-1]["stop"])
            self.owner[a:b] = j
            if ep["split"] == "train" and st["status"] == "eligible":
                self.first[a] = j
                self.length[a] = min(int(st["max_continuous_blocks_capped_at_5"]), 3)
                assert self.length[a] >= 1
                assert b >= a + 8*self.length[a] and not self.gap[a:a+8*self.length[a]-1].any()
        assert (self.owner >= 0).all()
        ordinary = set(map(int, self.starts["train"]))
        self.middle = np.array([i for i in sorted(ordinary) if i+8 in ordinary and i+16 in ordinary
                                and self.owner[i-7] == self.owner[i+23]
                                and not self.gap[i-7:i+23].any()], dtype=np.int64)
        self.batch_counts = []
        self.sampled_episodes = np.zeros(len(entries), dtype=int)

    def __getattr__(self, key):
        return getattr(self.base, key)

    def pack(self, ids, device):
        return V.Dataset.pack(self, ids, device)

    def _record(self, blocks):
        owners = self.owner[blocks.reshape(-1)]
        self.sampled_episodes += np.bincount(owners, minlength=len(self.sampled_episodes))
        counts = np.bincount(self.group_index[owners], minlength=len(GROUPS))
        self.batch_counts.append(counts.tolist())

    def plans(self, epoch, group):
        """I1 Train50 use50.py sampling order, including its final three-slot batch."""
        assert group == "B"  # selects the nonrecursive sampler shared by all four Train50 variants
        rng = np.random.default_rng(13000+T.SEED+epoch)
        first_pass = T.epoch_order(self.starts["train"], epoch)
        # If necessary, refill with a separately shuffled pass without crossing episode windows.
        ordinary_ids = np.concatenate([first_pass, T.epoch_order(self.starts["train"], epoch+EPOCHS)])
        starts = np.concatenate([rng.permutation(list(self.first)) for _ in range(639//len(self.first)+1)])
        starts = starts[:640].reshape(320, 2)
        mids = rng.choice(self.middle, size=(320, 2), replace=True)
        draws = rng.random((320, 4))
        self.batch_counts = []
        self.sampled_episodes.fill(0)
        offset = 0
        for batch in range(320):
            seeds = np.r_[starts[batch], mids[batch]]
            lengths = np.array([self.length.get(i, 3) for i in seeds])
            blocks = np.full((4,8), -1, dtype=np.int64)
            for step in range(3):
                active = lengths > step
                blocks[step,:4][active] = seeds[active] + 8*step
            ordinary = blocks < 0
            count = int(ordinary.sum())
            assert offset+count <= len(ordinary_ids)
            blocks[ordinary] = ordinary_ids[offset:offset+count]
            offset += count
            self._record(blocks)
            yield blocks, ordinary, draws[batch] < 0.
        assert offset+3 <= len(ordinary_ids)
        blocks = ordinary_ids[offset:offset+3].reshape(1,3)
        self._record(blocks)
        yield blocks, np.ones((1,3), bool), np.zeros(4, bool)


def protocol(ds):
    data = ds.root
    frozen = [T, E, E.M, E.G, V, graph, importlib.import_module("evaluate"), importlib.import_module("b3state")]
    weight = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
    return dict(group=TRAIN_GROUP, task="B3", observation_mode=MODE, observation_contract=DETAILS[MODE], budget=dict(epochs=50, updates=16050, slots_per_epoch=SLOTS_PER_EPOCH,
                    optimizer="AdamW", lr=1e-4, decay=1e-4, warmup=500, schedule_epochs=100,
                    ema=.995, seed=T.SEED, batch=32, micro=8, history=8, horizon=8),
                trainer=T.file_hash(Path(__file__)), frozen={Path(m.__file__).name:T.file_hash(Path(m.__file__)) for m in frozen},
                imagenet=T.file_hash(weight), cache_manifest_sha256=T.file_hash(data/"preflight.json"),
                indices={p:T.file_hash(data/p) for p in ("metadata.json","train.npy","val.npy","test.npy","startup.json","relative_train_ids.npy")},
                grouping=list(GROUPS), selection="minimum validation approach_mm, endpoint_mm, rotation_deg, then epoch at five-epoch intervals")


def audit(ds,run):
    """Validate the actual future labels, histories, split ownership, and all 50 epoch plans."""
    ep = ds.metadata["episodes"]
    startup = set(ds.first)
    fee = set()
    split_counts = {}
    for name, target in (("train",[24,26]),("val",[4,4]),("test",[4,4])):
        jj = [j for j,e in enumerate(ep) if e["split"]==name]
        assert np.bincount(ds.group_index[jj], minlength=len(GROUPS)).tolist()==target
        names = {ep[j]["episode_id"] for j in jj}
        assert len(names)==len(jj) and not names & fee
        fee.update(names)
        ids = ds.starts[name]
        assert set(ds.owner[ids]).issubset(jj) and np.array_equal(ds.owner[ids-7],ds.owner[ids+7])
        assert not ds.gap[ids[:,None]+np.arange(-7,7)].any()
        split_counts[name]=dict(episodes=len(jj),ordinary=len(ids),categories=target)
    ids = E.ready(ds)
    np.testing.assert_array_equal(ids, np.load(ds.root / "relative_train_ids.npy"))
    q = ds.state[ids,:6].astype(float)[:,None,:]
    goal = ds.command[ids[:,None]+np.arange(8),:6].astype(float)
    relative = E.G.relative(q,goal)
    np.testing.assert_allclose(ds.relative[ids], relative, atol=1e-5,rtol=1e-6)
    scale = np.maximum(np.percentile(abs(relative),99,axis=(0,1)),[1,1,1,.01,.01,.01])
    np.testing.assert_allclose(ds.metadata["command_scale"][:6],scale,rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(ds.metadata["command_center"][:6],0.,atol=0)
    geometry = E.G.check(q,goal)
    planned=[]
    for epoch in range(1,EPOCHS+1):
        digest=hashlib.sha256()
        for blocks,ordinary,_ in ds.plans(epoch,"B"):
            digest.update(blocks.astype("<i8").tobytes())
            digest.update(ordinary.tobytes())
            assert np.isfinite(ds.relative[blocks]).all() and np.isin(ds.owner[blocks],np.flatnonzero([e["split"]=="train" for e in ep])).all()
        assert set(np.flatnonzero(ds.sampled_episodes))==set(np.flatnonzero([e["split"]=="train" for e in ep]))
        assert len(ds.batch_counts)==321 and sum(map(sum,ds.batch_counts))==SLOTS_PER_EPOCH
        planned.append(dict(rows=digest.hexdigest(),count=np.sum(ds.batch_counts,axis=0).tolist()))
    pre = dict(verified=True,protocol=protocol(ds),scale=scale.tolist(),geometry=geometry,splits=split_counts,
               startup=len(startup),middle=len(ds.middle),train_label_rows=len(ids),epoch_plan=planned,
               relative_label_sha256=hashlib.sha256(np.ascontiguousarray(ds.relative[ids],dtype="<f4").tobytes()).hexdigest())
    T.json_write(run/"preflight.json",pre)
    print(json.dumps(dict(verified=True,splits=split_counts,geometry=geometry),ensure_ascii=False),flush=True)


def load_ema(ds, path, pre):
    return E.load_ema(ds,TRAIN_GROUP,pre,path)


def fresh(ds,pre):
    model=E.build(ds,TRAIN_GROUP,pre)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    return model,ema,T.make_optimizer(model,torch.device("cuda"))


def smoke(ds,run,pre):
    tmp=run/"smoke"
    tmp.mkdir(exist_ok=True)
    device=torch.device("cuda")
    model,ema,opt=fresh(ds,pre)
    with torch.no_grad(), T.precision(device):
        images,hist,q,prev,_,_=ds.pack(ds.starts["train"][:8],device)
        def probe(q,prev):
            obs,anchor=E.conditions(model,TRAIN_GROUP,q,prev)
            return model(images,hist,obs,anchor).float()
        native=probe(q,prev)
        feedback_change=float((native-probe(q+.3,prev)).abs().max())
        prior_change=float((native-probe(q,prev+.3)).abs().max())
        assert prior_change == 0.
        assert feedback_change == 0. if MODE == "none" else feedback_change > 0.
        augmented = augment_check(T,model,q,prev)
    trace,stats=E.pass_epoch(model,ema,opt,ds,ds.relative,TRAIN_GROUP,1,tmp,None,True)
    del model,ema,opt
    model,ema,opt=fresh(ds,pre)
    graph.install(T)(model,ds,ds.starts["train"][:8],device)
    captured,repeated=E.pass_epoch(model,ema,opt,ds,ds.relative,TRAIN_GROUP,1,tmp,None,True)
    torch.testing.assert_close(trace,captured,rtol=2e-4,atol=2e-5)
    assert stats["rows"]==repeated["rows"] and len(ds.batch_counts)==1 and sum(ds.batch_counts[0])==32
    checkpoint=tmp/"smoke_ema.pt"
    T.checkpoint_write(checkpoint,dict(ema=ema.state_dict(),group=TRAIN_GROUP,protocol=pre["protocol"],epoch=0))
    reloaded=load_ema(ds,checkpoint,pre)
    assert all(torch.equal(t,reloaded.state_dict()[k]) for k,t in ema.state_dict().items())
    with torch.no_grad(), T.precision(device):
        imgs,hist,q,p,_,_=ds.pack(ds.starts["val"][:8],device)
        obs,start=E.conditions(reloaded,TRAIN_GROUP,q,p)
        accepted=reloaded.denormalize(reloaded(imgs,hist,obs,start)).float()
        assert accepted.shape==(8,8,7) and torch.isfinite(accepted).all()
    result=dict(protocol=pre["protocol"],passed=True,batch=stats,counts=ds.batch_counts[0],groups=list(GROUPS),
                feedback_max_change=feedback_change, prior_max_change=prior_change, observation_augmentation=augmented, graph_max_difference=float((captured-trace).abs().max()),
                peak_gpu_mib=round(torch.cuda.max_memory_allocated()/2**20,2),validation_batch=8,
                ema_reload=True,smoke_weights_separate=True)
    T.json_write(tmp/"pass.json",result)
    print(json.dumps(dict(smoke=True,stats=stats,graph_diff=result["graph_max_difference"])),flush=True)


def train(ds,run,pre):
    device=torch.device("cuda")
    dest=run/TRAIN_GROUP;dest.mkdir(exist_ok=True)
    sample_dir=dest/"sampling";sample_dir.mkdir(exist_ok=True)
    assert read(run/"smoke/pass.json")["protocol"]==pre["protocol"]
    model,ema,opt=fresh(ds,pre)
    last_path=dest/"latest.pt"
    history=[]
    if last_path.is_file():
        ck=torch.load(last_path,map_location="cpu",weights_only=True)
        assert ck["group"]==TRAIN_GROUP and ck["protocol"]==pre["protocol"] and ck["steps"]==321*ck["epoch"]==321*len(ck["history"])
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optim"])
        history=ck["history"]
        del ck
        for item in history:
            assert item["sampling_sha256"]==T.file_hash(sample_dir/f"epoch_{item['epoch']:03}.json")
    graph.install(T)(model,ds,ds.starts["train"][:8],device)
    for epoch in range(len(history)+1,EPOCHS+1):
        expected=pre["epoch_plan"][epoch-1]
        record=E.pass_epoch(model,ema,opt,ds,ds.relative,TRAIN_GROUP,epoch,dest,expected["rows"])
        counts=np.sum(ds.batch_counts,axis=0)
        assert counts.tolist()==expected["count"] and len(ds.batch_counts)==321 and counts.sum()==SLOTS_PER_EPOCH
        report=dict(epoch=epoch, category_order=list(GROUPS),counts=counts.tolist(),per_optimizer_batch=ds.batch_counts,
                    by_episode={e["episode_id"]:int(n) for e,n in zip(ds.metadata["episodes"],ds.sampled_episodes) if n})
        sample_file=sample_dir/f"epoch_{epoch:03}.json"
        T.json_write(sample_file,report)
        record.update(sample_counts=counts.tolist(),sampling_sha256=T.file_hash(sample_file))
        history.append(record)
        state=dict(ema=ema.state_dict(),epoch=epoch,steps=321*epoch,group=TRAIN_GROUP,protocol=pre["protocol"])
        if epoch%5==0:T.checkpoint_write(dest/f"ema_{epoch:03}.pt",state)
        T.checkpoint_write(last_path,dict(**state,model=model.state_dict(),optim=opt.state_dict(),history=history))
        T.json_write(dest/"history.json",history)
        note=dict(stage="epoch_complete",at=T.stamp(),group=TRAIN_GROUP,**record)
        T.json_write(dest/"status.json",note)
        print(json.dumps(note,ensure_ascii=False),flush=True)
    assert len(history)==50 and history[-1]["steps"]==16050
    T.json_write(dest/"history.json",history)
    hashes={p.name:T.file_hash(p) for p in sorted(dest.glob("ema_*.pt"))}
    assert set(hashes)=={f"ema_{j:03}.pt" for j in range(5,51,5)}
    totals=np.sum([r["sample_counts"] for r in history],axis=0)
    assert int(totals.sum())==SLOTS_PER_EPOCH*EPOCHS
    T.json_write(dest/"sampling_totals.json",dict(categories=list(GROUPS),counts=totals.tolist(),actual_percent=(100*totals/totals.sum()).tolist(),slots=int(totals.sum()),updates=16050))
    T.json_write(dest/"status.json",dict(stage="complete",at=T.stamp(),steps=16050,epoch=50,sha=hashes))


def main():
    parser=argparse.ArgumentParser()
    for name in ("run","i1_v3_run","i1_train50"):
        parser.add_argument(name,type=Path)
    parser.add_argument("stage",choices=["preflight","smoke","train"])
    args=parser.parse_args()
    run=args.run.resolve()
    initialize(args.i1_v3_run,args.i1_train50)
    ds=Dataset(run/"cache")
    if args.stage=="preflight":
        audit(ds,run)
        return
    pre=read(run/"preflight.json")
    assert pre["verified"] and pre["protocol"]==protocol(ds)
    if args.stage=="smoke":smoke(ds,run,pre)
    else:train(ds,run,pre)

if __name__=="__main__":
    main()
