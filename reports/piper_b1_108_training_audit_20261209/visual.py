"""Verify the archived B1 pickup and blue-dish placement in the fixed overhead view."""
import argparse
from collections import Counter
from decimal import Decimal
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np


def row_frame(episode, row, role):
    sec = Decimal(int(row['sample_monotonic_ns'])) / Decimal(10**9)
    return episode / 'episode0' / 'camera' / 'color' / role / f'{sec:.6f}.jpg'


def fixed_blue_dish(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (87, 30, 65), (125, 160, 248))
    mask[103:] = 0
    mask[:, :150] = 0
    mask[:, 268:] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    if not 1600 < cv2.contourArea(hull) < 5750:
        return None
    return hull


def brown_regions(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    selection = cv2.inRange(hsv, (5, 30, 48), (35, 185, 230))
    _, _, stats, centers = cv2.connectedComponentsWithStats(selection)
    candidates = []
    for (x, y, w, h, area), xy in zip(stats[1:], centers[1:]):
        if 42 <= area <= 500 and 6 <= w <= 32 and 6 <= h <= 32 and area >= .31*w*h:
            candidates.append(tuple(map(float, xy)))
    return candidates


def grip_events(rows):
    width = np.array([r['feedback']['gripper_mm'] if r.get('feedback') else np.nan for r in rows])
    close = next((i for i in range(len(width)-2) if (width[i:i+3] < 50).all()), None)
    release = None
    if close is not None:
        release = next((i for i in range(close+3,len(width)-2) if (width[i:i+3] >= 50).all()), None)
        if release is None and len(width) > close+8:
            delta = width[close+8:] - width[close+4:-4]
            if np.isfinite(delta).any() and np.nanmax(delta) >= 5:
                release = int(np.nanargmax(delta))+close+6
    return close, release


def changed_skin_area(image, base):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,(0,35,65),(24,204,255))
    delta = np.max(cv2.absdiff(image,base),axis=2)
    mask[delta<28]=0
    mask[:, :85]=0
    mask[:5]=0
    mask[218:]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    _,_,s,_=cv2.connectedComponentsWithStats(mask)
    return int(max(s[1:,-1],default=0))


def inspect_episode(episode, rows, panel_dir=None, rank=None):
    """Return scalar visual evidence, optionally writing a private review strip."""
    episode = Path(episode)
    n = len(rows)
    files = {role: sorted((episode/'episode0/camera/color'/role).glob('*.jpg'), key=lambda p: Decimal(p.stem)) for role in ('overhead','wrist')}
    if any(len(paths) != n for paths in files.values()):
        raise ValueError('camera row count changed')
    @lru_cache(maxsize=100)
    def frame(role, k):
        path = files[role][k]
        if abs(int(Decimal(path.stem)*10**9)-int(rows[k]['sample_monotonic_ns'])) > 500:
            raise ValueError('camera row timestamp mismatch')
        raw=cv2.imread(str(path))
        if raw is None:
            return None
        return cv2.resize(raw,(320,240),interpolation=cv2.INTER_AREA)

    if n<5 or frame('overhead',0) is None:
        return dict(status='review_visibility',reason='initial_frame_missing')
    start=frame('overhead',0)
    hull=fixed_blue_dish(start)
    close,release=grip_events(rows)
    def detect(k):
        im=frame('overhead',k)
        if im is None:
            return [],[]
        points=brown_regions(im)
        dish=[] if hull is None else [p for p in points if cv2.pointPolygonTest(hull,p,True)>=2]
        source=[p for p in points if 88<p[0]<173 and 58<p[1]<167]
        return dish,source
    start_rows=[0,2,4]
    first=[detect(k) for k in start_rows]
    source=[p for _,points in first for p in points]
    # Source wood coordinates are known from the separate placement audit. Median
    # here also handles occasional extra dark patches at the edge of the arm.
    pickup=np.median(source,axis=0) if source else None
    begin=release if release is not None else (close if close is not None else n//2)
    sampled=sorted(set(range(begin,n,3))|{n-1})
    observed=[]
    possible_hand=[]
    for k in sampled:
        dish,src=detect(k)
        im=frame('overhead',k)
        if im is not None and changed_skin_area(im,start)>700:
            possible_hand.append(k)
        if len(dish)==1:
            observed.append((k,dish[0]))
    stable=[]
    for i in range(len(observed)):
        k,p=observed[i]
        batch=[v for v in observed[i:] if v[0]<=k+12]
        if len(batch)>=4 and batch[-1][0]-k>=8 and max(np.linalg.norm(np.asarray(v[1])-p) for v in batch)<=2.5:
            stable.append((k,batch[-1][0],list(np.round(np.median([v[1] for v in batch],axis=0),2))))
    end_cands,end_src=detect(n-1)
    end_near=bool(stable and end_cands and min(np.linalg.norm(np.asarray(p)-stable[-1][2]) for p in end_cands)<=3)
    vacated=bool(pickup is not None and not any(np.linalg.norm(pickup-p)<8 for p in end_src))
    clear_at_start=not any(d for d,s in first)
    confirmed=bool(hull is not None and clear_at_start and pickup is not None and vacated and stable and end_near)
    outcome=dict(status='blue_dish_stable' if confirmed else 'review_visibility',
                 close_row=close,release_row=release,plate_found=hull is not None,
                 plate_initially_empty=clear_at_start,source_detected=pickup is not None,
                 source_vacated_at_end=vacated,terminal_block_visible=end_near,
                 stable_rows=[stable[0][0],stable[0][1]] if stable else None,
                 last_stable_row=stable[-1][1] if stable else None,
                 first_stable_xy=stable[0][2] if stable else None,
                 sampled_after_release=len(sampled),sampled_inside_plate=len(observed),
                 possible_hand_rows=possible_hand)
    if panel_dir is not None:
        panel_dir=Path(panel_dir); panel_dir.mkdir(parents=True,exist_ok=True)
        placed=stable[0][1] if stable else min(begin+12,n-1)
        selected=[('overhead',0,'start'),('wrist',close if close is not None else n//3,'pick'),
                  ('wrist',begin,'release'),('overhead',placed,'placed'),
                  ('overhead',possible_hand[0] if possible_hand else n-1,'hand?' if possible_hand else 'end'),
                  ('overhead',n-1,'end')]
        tiles=[]
        for role,k,phase in selected:
            im=frame(role,k)
            im=im.copy() if im is not None else np.zeros((240,320,3),np.uint8)
            if phase in ('placed','end') and hull is not None:
                x,y,w,h=cv2.boundingRect(hull)
                im=im[max(0,y-24):min(240,y+h+24),max(0,x-36):min(320,x+w+36)]
            im=cv2.resize(im,(160,104),interpolation=cv2.INTER_AREA)
            im=cv2.copyMakeBorder(im,18,0,0,0,cv2.BORDER_CONSTANT,value=(22,22,22))
            cv2.putText(im, f'{int(rank or 0):03} {phase} r{k}',(2,13),0,.39,(245,245,245),1,cv2.LINE_AA)
            tiles.append(im)
        cv2.imwrite(str(panel_dir/f'{int(rank or 0):03}_{episode.name}.jpg'),np.hstack(tiles),[1,87])
    return outcome


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recordings',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    eps=[]
    for ep in sorted(args.recordings.glob('20261209_*'),reverse=True):
        if not (ep/'episode_summary.json').is_file():
            continue
        m=json.loads((ep/'episode_summary.json').read_bytes())
        if m.get('task')=='B1' and m.get('outcome')=='success':
            eps.append(ep)
    args.out.mkdir(parents=True,exist_ok=True)
    panels=args.out/'panels'
    report={}
    for rank,ep in enumerate(eps,1):
        rows=[json.loads(line) for line in (ep/'alignment.jsonl').read_bytes().splitlines() if line]
        report[ep.name]=inspect_episode(ep,rows,panels,rank)
    (args.out/'visual.json').write_text(json.dumps(report,indent=1),encoding='utf8')
    strips=sorted(panels.glob('*.jpg'))
    for j in range(0,len(strips),9):
        cv2.imwrite(str(args.out/f'contact_{j+1:03}_{min(j+9,len(strips)):03}.jpg'),
                    np.vstack([cv2.imread(str(p)) for p in strips[j:j+9]]),[1,87])
    print(json.dumps(dict(episodes=len(eps),states=Counter(x['status'] for x in report.values()),
                          hand_flags=sum(bool(x['possible_hand_rows']) for x in report.values()))))


if __name__=='__main__':
    main()
