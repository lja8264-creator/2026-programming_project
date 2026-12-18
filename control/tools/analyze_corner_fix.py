#!/usr/bin/env python3
"""Read-only comparison of recorded MORAI drives, never vehicle control."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def analyze(file):
    rows = [json.loads(line) for line in file.open()]
    pose = np.array([r['pose'] for r in rows])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pose[:, :2], axis=0), axis=1))]
    started = next((i for i, p in enumerate(pose) if p[3] > .5), len(rows))
    inactive = [i for i, r in enumerate(rows) if i >= started
                and not r['controller'].get('active') and r['controller'].get('message') != 'FINISHED']
    reasons = []
    for i in inactive:
        reason = rows[i]['controller'].get('message')
        if not reasons or reasons[-1] != reason: reasons.append(reason)
    stops = []
    begin = None
    for i, row in enumerate(rows):
        # Exclude departure and the legitimate final destination stop.
        stationary = (i >= started and abs(pose[i, 3]) < .15 and arc[-1]-arc[i] > 3.)
        if stationary and begin is None: begin = i
        if begin is not None and (not stationary or i == len(rows)-1):
            elapsed = rows[i]['elapsed_s']-rows[begin]['elapsed_s']
            if elapsed >= .5: stops.append(dict(elapsed_s=elapsed, start_s=rows[begin]['elapsed_s'], xy=pose[begin, :2].tolist()))
            begin = None
    result = json.loads(file.with_name(file.stem+'_result.json').read_text())
    routes = {tuple(r['controller']['route_stamp']) for r in rows[started:]
              if r['controller'].get('route_stamp')}
    report = dict(file=str(file), real_morai=True, finished=result['finished'], reason=result['reason'],
        elapsed_s=result['elapsed_s'], distance_m=float(arc[-1]), peak_speed_kmh=float(max(pose[:, 3])*3.6),
        emergency_latch_samples=sum(bool((r.get('safety') or {}).get('emergency_latched')) for r in rows),
        controller_inactive_samples_before_finish=len(inactive), inactive_reasons=reasons,
        stationary_episodes_before_last_3m=stops, route_stamp_count=len(routes),
        execution_prefix_samples=sum(bool((r['execution'].get('collision_braking_prefix') or {}).get('accepted')) for r in rows),
        planner_prefix_samples=sum(bool(((r.get('selection') or {}).get('collision_prefix') or {}).get('accepted')) for r in rows),
        limitations=['Stationary episode threshold: |v|<0.15m/s for at least0.5s, excluding final3m.',
                     'A successful recorded scenario does not validate every road, obstacle or speed.'])
    physical = file.with_name(file.stem+'_physical_stop.json')
    segment = (pose[:, 0]>180.) & (pose[:, 1]>=1450.) & (pose[:, 1]<=1470.)
    indices = np.flatnonzero(segment)
    if len(indices)>1:
        report['post_corner_segment'] = dict(map_x_min_m=180., map_y_range_m=[1450., 1470.],
            elapsed_s=rows[indices[-1]]['elapsed_s']-rows[indices[0]]['elapsed_s'],
            median_speed_kmh=float(np.median(pose[indices, 3])*3.6),
            low_speed_samples_under_1_5_mps=int(sum(pose[indices, 3]<1.5)))
    if physical.exists():
        check = json.loads(physical.read_text())
        report['physical_goal_stop'] = dict(confirmed=check['post_finish_physical_stop'], speed_mps=check['actual_speed_mps'], brake=check['brake'])
    return rows, pose, arc, inactive, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(2, len(args.files), figsize=(6*len(args.files), 9), squeeze=False)
    reports = []
    for col, file in enumerate(args.files):
        rows, pose, arc, inactive, report = analyze(file)
        reports.append(report)
        label = 'Before final correction' if col == 0 else f'After: repeat {col}'
        ax = axes[0, col]
        ax.plot(pose[:, 0], pose[:, 1], color='#1673bd', label='Actual vehicle')
        if inactive: ax.scatter(pose[inactive, 0], pose[inactive, 1], color='red', s=15, label='Control interrupted')
        ax.set_title(label); ax.set_aspect('equal', adjustable='datalim'); ax.legend(fontsize=8)
        ax.set_xlabel('Map x (m)'); ax.set_ylabel('Map y (m)')
        ax = axes[1, col]
        target = [(r.get('control') or {}).get('target_speed_mps', 0.)*3.6 for r in rows]
        ax.plot(arc, pose[:, 3]*3.6, color='#1673bd', label='Actual speed')
        ax.plot(arc, target, color='#dd8c00', alpha=.7, label='Requested speed')
        if inactive: ax.scatter(arc[inactive], pose[inactive, 3]*3.6, color='red', s=8)
        ax.set_xlabel('Recorded travel distance (m)'); ax.set_ylabel('Speed (km/h)'); ax.set_ylim(-.5, 32.)
        ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.suptitle('Recorded MORAI drives: same requested start and destination; safety checks retained')
    fig.tight_layout(); fig.savefig(args.output, dpi=140); plt.close(fig)
    args.output.with_suffix('.json').write_text(json.dumps(reports, indent=2)+'\n')
    print(json.dumps(reports, indent=2))


if __name__ == '__main__': main()
