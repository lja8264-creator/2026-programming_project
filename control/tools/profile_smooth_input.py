#!/usr/bin/env python3
"""Offline detector profile on saved arrays and the unchanged source config."""
import argparse
from dataclasses import asdict
import cProfile
import hashlib
import json
import os
from pathlib import Path
import pstats
import time

import numpy as np
import yaml
from morai_lidar_perception.detection_core import Config, detect


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=root / 'src/morai_lidar_perception/config/lidar.yaml')
    parser.add_argument('--cloud', action='append', type=Path)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--output', type=Path, default=root / 'verification/smooth_input_profile.json')
    args = parser.parse_args()
    if args.runs < 1:parser.error('--runs must be positive')
    parameters = yaml.safe_load(args.config.read_text())['lidar_obstacle_detector']['ros__parameters']
    config = Config(**{key: value for key, value in parameters.items() if key in asdict(Config())})
    config.validate()
    clouds = args.cloud or [root / 'verification' / name for name in (
        'profile_cloud.npy', 'dense_ground_corrected_cloud.npy',
        'flicker_profile_cloud.npy', 'stop_start_cloud_0.npy')]
    source = root / 'src/morai_lidar_perception/morai_lidar_perception/detection_core.py'
    report = dict(read_only_offline=True, production_modified=False, created_unix=time.time(),
                  source=str(source), source_sha256=digest(source), config_file=str(args.config),
                  config_sha256=digest(args.config), detector_config=asdict(config),
                  load_average=os.getloadavg(), cpu_count=os.cpu_count(), clouds=[],
                  limits='Saved arrays are used as stored; this excludes live decode, deskew, publication, executor scheduling and CPU contention. No freshness threshold or perception rule changed.')
    for path in clouds:
        points = np.load(path)
        timings = []
        for _ in range(args.runs):
            start = time.perf_counter(); result = detect(points, config)
            timings.append((time.perf_counter() - start) * 1000.)
        profiler = cProfile.Profile(); profiler.runcall(detect, points, config)
        stats = pstats.Stats(profiler)
        top = []
        for (filename, line, function), (primitive, calls, own, cumulative, _) in sorted(
                stats.stats.items(), key=lambda item: item[1][3], reverse=True)[:18]:
            top.append(dict(file=filename, line=line, function=function, calls=calls,
                            self_ms=own * 1000., cumulative_ms=cumulative * 1000.))
        report['clouds'].append(dict(file=str(path), sha256=digest(path), input_points=len(points),
            filtered_points=len(result.filtered), obstacle_points=len(result.obstacle_points),
            objects=len(result.objects), valid=result.valid, status=result.status,
            elapsed_ms=timings, median_ms=float(np.median(timings)), min_ms=min(timings),
            max_ms=max(timings), profile_total_ms=stats.total_tt * 1000., profile_top=top))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(args.output), clouds=[{key: row[key] for key in (
        'file', 'median_ms', 'objects', 'valid')} for row in report['clouds']]), indent=2))


if __name__ == '__main__':main()
