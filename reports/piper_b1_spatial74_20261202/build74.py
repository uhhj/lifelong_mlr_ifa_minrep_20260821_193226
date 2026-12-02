"""Prepare isolated copies of the frozen trainer and evaluator with a 74-demo manifest."""
from pathlib import Path
import sys
from prepare74 import RUN, read, write, sha, BASE_MANIFEST


def replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError('Archived source did not match: '+before)
    return source.replace(before, after)


def main(work):
    diag = work/'offline_diagnostics'
    base = diag/'b1_ode_lerobot_20261123'
    prior = diag/'b1_spatial_ode_20261201/matched_seed'
    pinned = {'train.py':'7de9d1012104ae81e497d5b7b5b85a53f12ff44dff7bded87441b324cb1fccf2',
              'spatial_policy.py':'a7609f1cf2b03d1912eefabc7aacd4bdb5d5d8c8de4f97e6c99dacbd2dd43e7e',
              'compare.py':'238797504fde54062e4133497bd204b231c8148eae50618c93847f52ef1de414',
              'prepare.py':'407f49a00d3c0b38392c650a6519c51401cc6bc9d32c82a88644c9b81eeb7ba7'}
    for key,h in pinned.items():
        assert sha(prior/key)==h
    code = RUN/'code'
    code.mkdir(exist_ok=True)
    meta=read(RUN/'ode_cache/metadata.json')
    manifest=sha(RUN/'manifest.json')
    assert meta['manifest_sha256']==manifest and meta['train_episodes']==len(meta['episodes'])==74
    (RUN/'prepare.py').write_bytes((prior/'prepare.py').read_bytes())
    original=base/'code/train_task.py'
    assert sha(original)=='31fc393c546c2f67156c139c75cc295e9abca5fddbd175d4a075dfb66ab65285'
    trainer=replace(original.read_text(),'len(ends) != 50','len(ends) != 74')
    trainer=replace(trainer,'train_episodes=50','train_episodes=74')
    (code/'train_task.py').write_text(trainer)
    path=code/'ode_policy_adapter.py'
    if not path.exists(): path.symlink_to(base/'code/ode_policy_adapter.py')
    specs=(base/'code/task_specs.py').read_text()
    specs=replace(replace(specs,BASE_MANIFEST,manifest),'9731',str(meta['rows']))
    (code/'task_specs.py').write_text(specs)

    policy=(prior/'spatial_policy.py').read_text()
    policy=replace(policy,'path_loss = error.square().mean()',
        'valid = torch.ones_like(error, dtype=torch.bool)\n'
        '        valid[..., 6] = batch["spatial"]["grip_valid"]\n'
        '        path_loss = masked_mean(error.square(), valid)')
    policy=replace(policy,'-(detached * error.detach()).sum(1) / detached.square().sum(1)',
        '-(detached * error.detach() * valid).sum(1) / (detached.square() * valid).sum(1).clamp_min(1e-12)')
    policy=replace(policy,'((.5 * (error.detach() / amplitude).square() + amplitude.log()).mean()',
        '(masked_mean(.5 * (error.detach() / amplitude).square() + amplitude.log(), valid)')
    (RUN/'spatial74_policy.py').write_text(policy)
    train=(prior/'train.py').read_text()
    train=replace(train,"base = work / 'offline_diagnostics/b1_ode_lerobot_20261123'","base = output")
    train=replace(train,'assert digest(archived) == TRAINER',f'assert digest(archived) == {sha(code/"train_task.py")!r}')
    train=replace(train,"assert digest(base / 'selection.json') == MANIFEST",
                  "assert digest(base / 'manifest.json') == coverage['manifest_sha256']")
    train=train.replace('from policy import','from spatial74_policy import')
    train=replace(train,"original = read(base / 'run/protocol.json')['config']",
                  "original = read(work / 'offline_diagnostics/b1_ode_lerobot_20261123/run/protocol.json')['config']")
    train=replace(train,"data['spatial'].update(critical_axis=current",
        "future = (idx[:, None] + self.future).minimum(self.end[idx, None])\n"
        "            data['spatial'].update(grip_valid=self.labels['grip_valid'][future], critical_axis=current")
    (RUN/'train74.py').write_text(train)

    compare=(prior/'compare.py').read_text()
    compare=replace(compare,"assert candidate['manifest_sha256'] == reference['manifest_sha256'] == MANIFEST",
        "assert reference['manifest_sha256'] == MANIFEST and candidate['manifest_sha256'] == digest(out/'manifest.json')")
    compare=replace(compare,"assert candidate['global_step'] == reference['global_step'] == 15250",
        "assert reference['global_step'] == 15250 and candidate['global_step'] == read(out/'run/protocol.json')['batches_per_epoch']*50")
    compare=replace(compare,"assert candidate['stats'] == reference['stats'] == stats",
        "assert reference['stats'] == stats and candidate['stats'] == read(out/'run/protocol.json')['stats']")
    compare=replace(compare,"build_spatial_policy(stats, candidate['config'])","build_spatial_policy(candidate['stats'], candidate['config'])")
    compare=replace(compare,'manifest_sha256=MANIFEST,','manifest_sha256=digest(out/"manifest.json"),')
    compare=replace(compare,'optimizer_updates=15250','optimizer_updates=read(out/"run/protocol.json")["batches_per_epoch"]*50')
    # Inference implementation remains the frozen spatial architecture.
    (RUN/'spatial_policy.py').write_bytes((prior/'spatial_policy.py').read_bytes())
    (RUN/'compare74.py').write_text(compare)
    for path in [RUN/'train74.py',RUN/'spatial74_policy.py',RUN/'compare74.py',code/'train_task.py']:
        compile(path.read_text(),str(path),'exec')
    write(RUN/'source_identity.json',dict(parent=pinned,combined_manifest=manifest,
          derived={str(p.relative_to(RUN)):sha(p) for p in (RUN/'train74.py',RUN/'spatial74_policy.py',
                  RUN/'compare74.py',code/'train_task.py',code/'task_specs.py')}))


if __name__=='__main__':
    main(Path(sys.argv[1]))
