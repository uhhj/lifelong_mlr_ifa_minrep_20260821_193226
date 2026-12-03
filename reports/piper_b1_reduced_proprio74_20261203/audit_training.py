"""Verify the completed optimizer schedule and record small, shareable evidence."""
from pathlib import Path
import json
import sys

from placement_replay import read, save, sha, summarize


def audit(work, dest):
    base=work/'offline_diagnostics/b1_spatial74_20261202'
    old=read(base/'run/protocol.json')
    new=read(dest/'run/protocol.json')
    assert old['stats']==new['stats']
    assert all(old[k]==new[k] for k in old if k!='config')
    assert {k:v for k,v in old['config'].items() if k!='spatial_variant'}=={
            k:v for k,v in new['config'].items() if k!='spatial_variant'}
    epochs=read(dest/'run/epochs.json')
    assert len(epochs)==50 and all(row['epoch']==i and row['global_step']==504*i
                 and row['samples']==16126 for i,row in enumerate(epochs,1))
    metrics=read(dest/'results.json')
    assert metrics['metrics']==summarize(read(dest/'outcomes.json'))
    assert sha(dest/'run/epoch_50.pt')==metrics['candidate_sha256']
    assert sha(base/'run/epoch_50.pt')==metrics['baseline_sha256']
    hashes={name:sha(dest/name) for name in ('manifest.json','supervision.npz','spatial74_policy.py',
                'train74.py','prepare_candidate.py','placement_replay.py','run/epochs.json')}
    assert hashes['manifest.json']==new['data_manifest_sha256']
    receipt=dict(training_episodes=new['train_episodes'],validation_episodes=new['validation_episodes'],
                complete_epochs=len(epochs),steps=epochs[-1]['global_step'],samples_per_epoch=16126,
                elapsed_epoch_seconds=sum(x['seconds'] for x in epochs),
                config=new['config'],trainable_parameters=new['model_parameters'],source_sha256=hashes,
                candidate_sha256=metrics['candidate_sha256'],baseline_sha256=metrics['baseline_sha256'],
                roi_ltrb_input128=[0,30,120,122],proprioception_frames=1,camera_frames=8,
                integration_anchor='current_measured_state',crop_offsets_shared_within_each_view=True,
                recorded_checkpoints_published=False)
    save(dest/'training_receipt.json',receipt)


if __name__=='__main__':
    audit(Path(sys.argv[1]),Path(__file__).resolve().parent)
