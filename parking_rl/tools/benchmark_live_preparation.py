"""Time real-input parking preparation without transmitting vehicle commands."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',required=True)
p.add_argument('--target',default='angled_11')
a=p.parse_args();root=Path(a.output);root.mkdir(exist_ok=False,parents=True)
start=time.monotonic();wall=time.time()
metrics=dict(vehicle_commands_requested=False,started_host_epoch_s=wall)
with (root/'commands.log').open('w') as log:
    command=[sys.executable,'rear_parking/tools/capture_rviz_parking.py','--until-ready','--seconds','6','--with-obstacles','--output',str(root/'snapshot.json')]
    r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT);captured=time.monotonic()
    metrics.update(capture_process_wall_seconds=captured-start,capture_returncode=r.returncode)
    if r.returncode==0:
        command=[sys.executable,'-m','parking_rl.direct_session','--config','rear_parking/configs/ppo_map_catalog_v4/config.yaml','--bundle','rear_parking/runs/parking_map_catalog_v4','--snapshot',str(root/'snapshot.json'),'--target',a.target,'--output',str(root/'session'),'--seconds','1']
        r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        metrics.update(session_process_wall_seconds=time.monotonic()-captured,session_returncode=r.returncode)
metrics['total_wall_seconds']=time.monotonic()-start
path=root/'session/live/events.jsonl'
if path.exists():
    for line in path.read_text().splitlines():
        event=json.loads(line)
        if event['kind']=='preflight_passed':
            delta=event['ros_s']-wall
            metrics['host_clock_read_only_preflight_seconds']=delta if 0<=delta<=metrics['total_wall_seconds'] else None
            break
(root/'timing.json').write_text(json.dumps(metrics,indent=2)+'\n')
print(json.dumps(metrics,indent=2))
