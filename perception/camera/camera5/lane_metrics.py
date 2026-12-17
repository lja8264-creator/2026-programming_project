"""Read-only Camera-1 output availability; this is not ground-truth accuracy."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time


FRAME_STATUSES={'detected','estimated','held','not found'}


def fit_present(value):
    if not isinstance(value,dict):return False
    values=value.get('coefficients')
    return (isinstance(values,list)and len(values)==3
        and all(type(v)in(int,float)and math.isfinite(v)for v in values))


class Metrics:
    def __init__(self):
        self.seen=set();self.counts=Counter();self.statuses=Counter();self.processing_ms=[]
        self.missing_run=self.longest_missing_run=0

    def add(self,data,now=None):
        self.counts['messages']+=1
        if not isinstance(data,dict):self.counts['malformed']+=1;return
        status=data.get('status')
        if status not in FRAME_STATUSES:
            self.counts['non_frame_reports']+=1;return
        if data.get('frame_id')!='Camera-1' or data.get('coordinate_system')!='bev_pixels':
            self.counts['other_frame_or_schema']+=1;return
        stamp=data.get('stamp',{});sec,ns=stamp.get('sec'),stamp.get('nanosec')
        if type(sec)is not int or type(ns)is not int or sec<=0 or not 0<=ns<10**9:
            self.counts['malformed']+=1;return
        key=(sec,ns)
        if key in self.seen:self.counts['duplicate_frames']+=1;return
        self.seen.add(key);self.counts['processed_frames']+=1;self.statuses[status]+=1
        left,right,center=[fit_present(data.get(k))for k in ('left','right','center')]
        self.counts['left_present_frames']+=left;self.counts['right_present_frames']+=right
        strict=bool(status=='detected'and left and right and center)
        estimated=bool(status=='estimated'and center)
        held=bool(status=='held'and center)
        self.counts['both_lanes_and_center_detected_frames']+=strict
        self.counts['estimated_center_frames']+=estimated
        self.counts['held_center_frames']+=held
        self.counts['center_absent_frames']+=not center
        if now is not None:
            fresh=0<=now-(sec+ns/1e9)<=.3
            self.counts['fresh_both_lanes_and_center_frames']+=strict and fresh
            self.counts['delayed_or_future_frame_reports']+=not fresh
        self.missing_run=0 if strict else self.missing_run+1
        self.longest_missing_run=max(self.longest_missing_run,self.missing_run)
        cost=data.get('processing_ms')
        if type(cost)in(int,float)and math.isfinite(cost)and cost>=0:self.processing_ms.append(cost)

    def result(self,duration):
        count=self.counts['processed_frames']
        def percent(key):return round(100*self.counts[key]/count,2)if count else None
        return dict(metric='Camera-1 node-reported detection availability, not accuracy',
            measurement_seconds=round(duration,3),counts=dict(self.counts),statuses=dict(self.statuses),
            both_lanes_and_center_detection_percent=percent('both_lanes_and_center_detected_frames'),
            left_present_percent=percent('left_present_frames'),right_present_percent=percent('right_present_frames'),
            estimated_center_percent=percent('estimated_center_frames'),held_center_percent=percent('held_center_frames'),
            fresh_both_lanes_and_center_percent=percent('fresh_both_lanes_and_center_frames'),
            processed_output_fps=round(count/duration,2)if duration>0 else None,
            longest_pair_detection_miss_frames=self.longest_missing_run,
            mean_processing_ms=round(sum(self.processing_ms)/len(self.processing_ms),2)if self.processing_ms else None,
            precision=None,recall=None,f1=None,
            ground_truth_available=False,
            limitation='Processed output frames only. STALE/WAITING reports are not image frames; frame loss is not included in this denominator.')


def main():
    parser=argparse.ArgumentParser(description='Read-only Camera-1 lane detection rate')
    parser.add_argument('--seconds',type=float,default=20.)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not math.isfinite(args.seconds)or not 1<=args.seconds<=3600:parser.error('seconds must be 1..3600')
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
    rclpy.init();node=rclpy.create_node('camera1_lane_rate_observer');metrics=Metrics()
    def callback(msg):
        try:data=json.loads(msg.data)
        except (TypeError,ValueError):data=None
        metrics.add(data,node.get_clock().now().nanoseconds/1e9)
    sub=node.create_subscription(String,'/perception/lane_detection',callback,qos_profile_sensor_data)
    started=time.monotonic()
    try:
        while time.monotonic()-started<args.seconds:rclpy.spin_once(node,timeout_sec=.05)
    except KeyboardInterrupt:pass
    finally:
        result=metrics.result(time.monotonic()-started)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
        count=result['counts'].get('processed_frames',0)
        if count:
            hit=result['counts'].get('both_lanes_and_center_detected_frames',0)
            print(f'Camera-1 양쪽 차선+중앙선 검출률: {result["both_lanes_and_center_detection_percent"]:.2f}% ({hit}/{count} 프레임)')
        else:print('Camera-1 처리 프레임이 없어 검출률을 계산할 수 없습니다.')
        print(json.dumps(result,indent=2,ensure_ascii=False))
        node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
