"""Read-only audit of the model/UDP/front-wheel angle scale, in radians.

Archived telemetry can establish the mapping used by that recording. It does
not certify a different/current MORAI vehicle or measure its full-lock limit.
No sockets, vehicle commands, model migration or training-setting changes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np
from .morai_probe_analysis import aligned_samples


def audit_record(record, configured_max_rad):
    if not math.isfinite(configured_max_rad) or not 0 < configured_max_rad < 1.4:
        raise ValueError('Invalid front-wheel maximum angle')
    record = Path(record); samples = aligned_samples(record)
    phases = {}; accepted = []
    for sample in samples:
        if sample['phase'] not in ('steer_positive', 'steer_negative'): continue
        start = phases.setdefault(sample['phase'], sample['time'])
        if sample['time'] - start < .8 or abs(sample['speed']) > .02: continue
        command = sample['command']; packet = bytes.fromhex(command['packet_hex'])
        fields = struct.unpack_from('<BBBfffff', packet, 30); wire = float(fields[-1])
        if not .1 <= abs(wire) <= 1. or abs(sample['raw_steer']) < .03: continue
        # The existing parking transport maps canonical left-positive to -wire.
        effective_max = sample['raw_steer'] / -wire
        if not math.isfinite(effective_max) or not 0 < effective_max < 1.4:
            raise ValueError('Recorded steering feedback sign/scale differs')
        accepted.append(dict(wire=wire, effective_max=effective_max,
            error=sample['raw_steer'] - (-wire * configured_max_rad)))
    sides = [r for r in accepted if r['wire'] > 0], [r for r in accepted if r['wire'] < 0]
    if min(map(len, sides)) < 10:
        raise ValueError('Need settled stationary measured steering in both directions')
    maxima = np.array([r['effective_max'] for r in accepted]); error = np.array([r['error'] for r in accepted])
    inferred = float(np.median(maxima))
    return dict(record=str(record.resolve()), record_sha256=hashlib.sha256(record.read_bytes()).hexdigest(),
        samples=len(accepted), samples_by_wire_sign=[len(s) for s in sides],
        configured_max_deg=math.degrees(configured_max_rad),
        inferred_effective_max_deg=math.degrees(inferred),
        measured_angle_rmse_deg=math.degrees(float(np.sqrt(np.mean(error**2)))),
        mapping_matches_configuration=bool(abs(inferred-configured_max_rad) <= math.radians(.5)
                                           and np.max(np.abs(error)) <= math.radians(.5)),
        full_lock_measured=False, current_vehicle_verified=False, vehicle_commands_sent=False,
        scope='Archived normalized-command/front-wheel mapping, not current vehicle full-lock certification')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record'); parser.add_argument('--max-steer-deg', type=float, required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(); output = Path(args.output)
    if output.exists(): raise ValueError('Preserve previous steering audits')
    report = audit_record(args.record, math.radians(args.max_steer_deg))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__': main()
