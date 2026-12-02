"""Build lightweight training provenance from final archived stdout-independent records."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else digest_stream(f)

def digest_stream(f):
    h=hashlib.sha256()
    for block in iter(lambda:f.read(2**20),b''):
        h.update(block)
    return h.hexdigest()

assert read(root/'eval_state.json')['state']=='complete'
run=root/'run'
protocol=read(run/'protocol.json')
history=read(run/'epochs.json')
cfg=protocol['config']
assert (cfg['task'],cfg['batch_size'],cfg['seed'],cfg['history_steps'],cfg['action_steps'])==('B1',32,42,8,8)
assert history[-1]['global_step']==cfg['epochs']*protocol['batches_per_epoch']==25200
identity=read(root/'metrics.json')['identity']
checkpoint=sha(run/'epoch_50.pt')
assert checkpoint==identity['candidate_sha256']
assert cfg['spatial_supervision_sha256']==read(root/'coverage.json')['supervision_sha256']
assert protocol['data_manifest_sha256']==identity['manifest_sha256']==sha(root/'manifest.json')
receipt=dict(verified_at=datetime.now(timezone.utc).isoformat(),checkpoint_sha256=checkpoint,
             manifest_sha256=protocol['data_manifest_sha256'],supervision_sha256=cfg['spatial_supervision_sha256'],
             epochs=history,training_episodes=protocol['train_episodes'],validation_episodes=protocol['validation_episodes'],
             sample_count=protocol['rows_per_epoch'],batches_per_epoch=protocol['batches_per_epoch'],
             seed=cfg['seed'],batch_size=cfg['batch_size'],candidate='epoch_50 EMA')
dest=root/'training_receipt.json'
tmp=dest.with_suffix('.tmp')
tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
tmp.replace(dest)
print('FINAL_WEIGHT_VERIFIED',checkpoint)
