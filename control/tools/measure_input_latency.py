#!/usr/bin/env python3
"""Read-only timing observer. No publishers, services or vehicle commands."""
import argparse,json,time
from collections import Counter
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=8.)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not 1<=args.seconds<=60:parser.error('seconds must be 1..60')
    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    from std_msgs.msg import String
    rclpy.init();node=rclpy.create_node('read_only_input_latency')
    samples={};states=Counter();invalid=Counter()
    def add(key,value):
        if isinstance(value,(int,float)) and np.isfinite(value):samples.setdefault(key,[]).append(float(value))
    def diagnostic(msg):
        for status in msg.status:
            states['lidar:'+status.message]+=1
            for item in status.values:
                if item.key in ['processing_ms','publish_ms','decode_ms','deskew_ms','detection_ms','scan_age_seconds']:
                    try:add('lidar_'+item.key,float(item.value))
                    except ValueError:pass
    def timing(msg):
        data=json.loads(msg.data)
        add('canonical_age_s',data.get('source_age_s'))
        add('bridge_processing_ms',data.get('bridge_processing_ms'))
    def execution(msg):
        data=json.loads(msg.data);states['execution:'+str(data.get('reason'))]+=1
        add('execution_processing_ms',data.get('processing_ms'))
        if not data.get('active_path_valid'):invalid[str(data.get('reason'))]+=1
    node.create_subscription(DiagnosticArray,'/lidar/status',diagnostic,10)
    node.create_subscription(String,'/safety/occupancy_timing',timing,10)
    node.create_subscription(String,'/planning/execution_status',execution,10)
    try:
        end=time.monotonic()+args.seconds
        while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.05)
        metrics={k:dict(count=len(v),median=float(np.median(v)),p95=float(np.percentile(v,95)),maximum=max(v))for k,v in samples.items()}
        result=dict(read_only=True,observation_seconds=args.seconds,metrics=metrics,status_counts=dict(states),nonvalid_execution_reasons=dict(invalid))
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))
    finally:node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
