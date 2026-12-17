"""Confirmed sign mode: persistent road context, fresh map-bound consumers."""
import json,math,time

MINIMUM_110_CONFIDENCE=.5
# speed_110 sign unlocks HIGHWAY mode; cruise after merging is 100 km/h.
HIGHWAY_CRUISE_KMH=100.


def finite(value):return type(value)in(int,float)and math.isfinite(value)


class HighwaySignConfirmation:
    def __init__(self):self.reset()
    def reset(self):
        self.highway=False;self.last_image=0.;self.first=0.;self.count=0;self.box=None;self.confirmed_at=None

    def observe(self,event,now):
        if not isinstance(event,dict)or event.get('source')!='LABELING_FINAL_SIGN':return False
        stamp=event.get('image_stamp_s')
        if not finite(stamp)or not 0<=now-stamp<=.5 or stamp<=self.last_image:return False
        width,height=event.get('width'),event.get('height')
        if not all(type(v)is int and 32<=v<=8192 for v in(width,height)):return False
        detections=event.get('detections')
        if not isinstance(detections,list)or len(detections)>100:return False
        boxes=[]
        for item in detections:
            if not isinstance(item,dict)or item.get('class_name')!='speed_110':continue
            confidence=item.get('confidence');box=item.get('box')
            if not finite(confidence)or not MINIMUM_110_CONFIDENCE<=confidence<=1. or not isinstance(box,list)or len(box)!=4:continue
            if not all(finite(v)for v in box):continue
            a,b,c,d=box
            if not(0<=a<c<=width and 0<=b<d<=height and c-a>=12 and d-b>=12):continue
            boxes.append((confidence,box))
        previous=self.last_image;self.last_image=stamp
        if not boxes:self.count=0;self.box=None;return False
        box=max(boxes,key=lambda pair:pair[0])[1]
        same=False
        if self.box is not None:
            a,b,c,d=box;e,f,g,h=self.box
            intersection=max(0.,min(c,g)-max(a,e))*max(0.,min(d,h)-max(b,f))
            union=(c-a)*(d-b)+(g-e)*(h-f)-intersection
            same=intersection/max(union,1e-9)>=.25
        if not same or stamp-previous>.5:self.count=1;self.first=stamp
        else:self.count+=1
        self.box=box
        if self.count>=3 and stamp-self.first>=.2:
            changed=not self.highway;self.highway=True;self.confirmed_at=stamp;return changed
        return False


def road_speed_limit(payload,now,received_age,state,base_kmh):
    """Missing mode falls back to normal cruise, never grants highway speed."""
    if state is None or not isinstance(payload,dict):return base_kmh,False
    try:
        state_stamp=state.header.stamp.sec+state.header.stamp.nanosec/1e9
        if (state.status!=state.VALID or payload['map_id']!=state.map_id
                or payload['frame_id']!=state.header.frame_id or payload['input_valid']is not True):return base_kmh,False
        if not all(finite(v)for v in(now,received_age,payload['stamp_s'],payload['state_stamp_s'],state_stamp)):return base_kmh,False
        if not(0<=received_age<=.5 and 0<=now-payload['stamp_s']<=.5
                and 0<=now-payload['state_stamp_s']<=.5 and 0<=now-state_stamp<=.5):return base_kmh,False
        if payload['mode']=='HIGHWAY'and payload['cruise_kmh']==HIGHWAY_CRUISE_KMH and payload['merge_follow_gap_m']==23.:
            confirmed=payload['confirmed_image_stamp_s']
            if finite(confirmed)and 0<confirmed<=payload['stamp_s']:return HIGHWAY_CRUISE_KMH,True
    except (KeyError,TypeError,ValueError,AttributeError):pass
    return base_kmh,False


class RoadSpeedClient:
    def __init__(self,node,base_kmh):
        from rcl_interfaces.msg import ParameterDescriptor
        from rclpy.qos import QoSProfile,DurabilityPolicy
        from rclpy.callback_groups import ReentrantCallbackGroup
        from std_msgs.msg import String
        self.node=node;self.base_kmh=base_kmh;self.latest=None;self.highway=False
        self.enabled=node.declare_parameter('speed_sign_highway_enabled',False,ParameterDescriptor(read_only=True)).value
        self.ceiling_kmh=110. if self.enabled else base_kmh
        if self.enabled:
            self.group=ReentrantCallbackGroup()
            node.create_subscription(String,'/behavior/road_speed_mode',self.on_mode,
                QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL),callback_group=self.group)

    def on_mode(self,msg):
        try:self.latest=(json.loads(msg.data),time.monotonic())
        except (TypeError,ValueError):self.latest=None

    def speed(self,state):
        if not self.enabled:return self.base_kmh
        latest=self.latest
        payload,received=latest if latest is not None else (None,0.)
        speed,self.highway=road_speed_limit(payload,self.node.get_clock().now().nanoseconds/1e9,
            time.monotonic()-received,state,self.base_kmh)
        return speed
