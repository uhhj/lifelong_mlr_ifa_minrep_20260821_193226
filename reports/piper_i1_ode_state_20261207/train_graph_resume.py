"""Resume a formal I1 checkpoint with only the fixed-size training RK4 graphed."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from weakref import ref

sys.dont_write_bytecode = True

import torch
from torch import nn


MICROBATCH = 8


def signature(args):
    return tuple((a.shape, a.dtype, a.device, a.stride(), a.requires_grad) for a in args)


class FieldOnly(nn.Module):
    def __init__(self, model, eager, precision, device):
        super().__init__()
        # Register exactly the live field parameter objects that the formal optimizer owns.
        self.field = model.field
        self.eager = eager
        self.precision = precision
        self.device = device

    def forward(self, anchor, obs, condition):
        with self.precision(self.device):
            return self.eager(self, anchor, obs, condition)


def emit(event, **values):
    print(json.dumps(dict(rk4_graph=event, **values)), flush=True)


def own_first_field_grad(field):
    """Prevent a graphed backward scratch tensor from being installed as leaf .grad."""
    def hook_for(parameter):
        lookup = ref(parameter)

        def keep(gradient):
            current = lookup()
            # PyTorch #181723. A leaf with no buffer may steal the incoming tensor.
            # A clone is needed once after zero_grad(set_to_none=True). An existing
            # eager/owned buffer can accumulate subsequent scratch inputs directly.
            return gradient.clone() if current is not None and current.grad is None else gradient

        return keep

    return [parameter.register_hook(hook_for(parameter)) for parameter in field.parameters()]


def install(trainer):
    eager = trainer.I1Policy.integrate
    base_precision = trainer.precision
    base_epoch = trainer.run_epoch
    owner = graph = fixed = None
    logged_replay = False
    hooks = None

    def integrate(model, *args):
        nonlocal logged_replay
        if (not model.training or not torch.is_grad_enabled()
                or args[0].device.type != "cuda" or len(args[0]) != MICROBATCH):
            return eager(model, *args)
        spec = signature(args)
        if model is owner and graph is not None and spec == fixed:
            out = graph(*args)
            if not logged_replay:
                logged_replay = True
                emit("first_replay", microbatch=MICROBATCH)
            return out
        return eager(model, *args)

    def prepare(model, cache, ids, device):
        nonlocal owner, graph, fixed, hooks
        if owner is not None:
            return
        if torch.is_autocast_enabled():
            raise RuntimeError("RK4 capture requires the epoch setup outside autocast")
        if len(ids) != MICROBATCH:
            raise ValueError("RK4 capture requires one full training microbatch")
        started = perf_counter()
        imgs, history, raw, prior, future, _ = cache.batch(ids, device)
        with torch.no_grad():
            obs = model.state_normalized(raw)
            anchor, _ = trainer.normalize_supervision(model, prior, future)
            with base_precision(device):
                condition = model.encode(imgs, history)
        # The selected indices and encoder provide representative shapes and dtypes.
        # No normal training RNGs, loss calls or optimizer updates have happened yet.
        samples = (anchor.contiguous(), obs, condition.requires_grad_())
        owner, fixed = model, signature(samples)
        field = FieldOnly(owner, eager, base_precision, device)
        emit("capture_started", microbatch=MICROBATCH, device=str(device))
        graph = torch.cuda.make_graphed_callables(field, samples, allow_unused_input=True)
        hooks = own_first_field_grad(owner.field)
        emit("active", microbatch=MICROBATCH, capture_seconds=round(perf_counter()-started, 4),
             owned_gradient_hooks=len(hooks))

    def run_epoch(model, cache, split, epoch, batch_size, microbatch, device, **settings):
        if owner is None and split == "train" and settings.get("optimizer") is not None:
            prepare(model, cache, trainer.epoch_order(cache.starts[split], epoch)[:MICROBATCH], device)
        return base_epoch(model, cache, split, epoch, batch_size, microbatch, device, **settings)

    trainer.I1Policy.integrate = integrate
    trainer.run_epoch = run_epoch
    return prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--code", type=Path, required=True)
    args, formal = parser.parse_known_args()
    check = argparse.ArgumentParser(add_help=False)
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--device", default="cuda")
    check.add_argument("--microbatch", default=MICROBATCH, type=int)
    check.add_argument("--smoke", action="store_true")
    options, _ = check.parse_known_args(formal)
    if options.smoke or options.microbatch != MICROBATCH or torch.device(options.device).type != "cuda":
        parser.error("The resume wrapper requires CUDA and formal microbatch 8")
    if not (options.out / "latest.pt").is_file():
        parser.error("Existing formal latest.pt required")
    code = args.code.resolve(strict=True)
    sys.path.insert(0, str(code))
    import train as trainer

    if Path(trainer.__file__).resolve() != code / "train.py":
        parser.error("Unexpected trainer module")
    device = torch.device(options.device)
    torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    install(trainer)
    sys.argv = [str(code / "train.py"), *formal]
    trainer.main()


if __name__ == "__main__":
    main()
