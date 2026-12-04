"""Compare EMA checkpoints at the same archived field time and natural close windows."""
import argparse
import json
import math
import statistics
from pathlib import Path


STEPS = (800, 3000, 6000, 9600, 10000, 24800, 25200)


def read(file):
    return json.loads(file.read_bytes())


def summarize(field, natural):
    if field['sha256'] != natural['sha256']:
        raise ValueError('Field and natural replays used different weights')
    pose = field['results']['dec']['field_minimum_time']
    reach, side, height = pose['block_relative_radial_lateral_z_mm']
    lowest = field['results']['dec']['lowest_before_3s']
    episodes = {}
    for episode in natural['episodes']:
        if episode['trained']:
            continue
        final = episode['windows'][-1]
        assert final['relative_to_close'] == 0 and final['end'] - final['start'] == 7
        timing = episode['fixed8_teacher_forced']
        episodes[episode['id']] = dict(
            error_mm=final['planar_feedback_error_mm'], expert_close=episode['measured_close'],
            first=timing['recorded']['predicted_close'], delta=timing['recorded']['delta_frames'],
            three_delta=timing['recorded']['first_three_delta'],
            fixed_width_delta=timing['fixed_65p54']['delta_frames'])
    assert len(episodes) == 3
    return dict(sha256=field['sha256'], field_time_s=pose['t_s'], reach_mm=reach,
                side_mm=side, height_mm=height, field_planar_mm=math.hypot(reach,side),
                lowest_before_3s=lowest,
                first_virtual_close=field['results']['dec'].get('first_predicted_close'), natural=episodes,
                natural_median_mm=statistics.median(x['error_mm'] for x in episodes.values()))


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('run',type=Path)
    cli.add_argument('baselines',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--partial',action='store_true')
    args=cli.parse_args()
    results={}
    for name in ('74','24'):
        results['archived_'+name]=summarize(read(args.baselines/f'model{name}.json'),
                                            read(args.baselines/f'natural{name}.json'))
    for step in STEPS:
        field=args.run/f'field_{step:05d}.json'
        natural=args.run/f'natural_{step:05d}.json'
        if args.partial and not (field.is_file() and natural.is_file()):
            continue
        row=summarize(read(field),read(natural))
        assert row['natural'].keys()==results['archived_24']['natural'].keys()
        results[str(step)]=row
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False))
