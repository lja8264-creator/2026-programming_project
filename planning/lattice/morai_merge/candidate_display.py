"""Merge-local candidates and predicted occupied corridors on a private topic."""
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker,MarkerArray
from rclpy.duration import Duration


def candidate_markers(header,candidates,corridors,z,show_corridors=False,rear_corridors=(),selected_blue=True):
    array=MarkerArray();clear=Marker();clear.header=header;clear.action=Marker.DELETEALL
    array.markers.append(clear)
    def line(ns,index,xy,color,width,closed=False):
        m=Marker();m.header=header;m.ns=ns;m.id=index;m.type=Marker.LINE_STRIP
        m.pose.orientation.w=1.;m.scale.x=width;m.color.r,m.color.g,m.color.b=color;m.color.a=.9
        m.lifetime=Duration(seconds=.5).to_msg()
        m.points=[Point(x=float(p[0]),y=float(p[1]),z=float(z))for p in xy]
        if closed and m.points:m.points.append(m.points[0])
        array.markers.append(m)
    for c in candidates:
        path=c.get('path')
        if path is None:continue
        color=(.1,.55,1.)if selected_blue and c['selected']and c['valid']else (1.,.85,.1)if c['valid']else (1.,.15,.1)
        line('merge_local_candidates',c['index'],path['xy'],color,.26 if c['selected']else .1)
        label=Marker();label.header=header;label.ns='merge_local_candidate_labels';label.id=c['index']
        label.type=Marker.TEXT_VIEW_FACING;label.pose.orientation.w=1.;label.scale.z=.4
        label.color.r,label.color.g,label.color.b=color;label.color.a=1.
        label.pose.position=Point(x=float(path['xy'][-1,0]),y=float(path['xy'][-1,1]),z=float(z+1.))
        label.text=c['name']+((' SELECTED'if selected_blue else ' PROPOSED')if c['selected']else '')+'\n'+c['reason']
        if 'candidate_id' in c:
            risk=c.get('motion_check') or {}
            label.text+=f" [{c['assessment']}]"
            if 'obstacle_id' in risk:
                label.text+=f" ID {risk['obstacle_id']}"
                if 'first_risk_s' in risk:label.text+=f" / {risk['first_risk_s']:.2f}s"
        label.lifetime=Duration(seconds=.5).to_msg();array.markers.append(label)
    for ob in corridors if show_corridors else ():
        line('predicted_object_occupancy',ob['id'],ob['polygon'],(1.,.45,.05),.09,True)
    for ob in rear_corridors:
        trajectory=ob.get('prediction_path')
        line('merge_rear_prediction',ob['id'],ob['polygon']if trajectory is None else trajectory,
            (.9,.35,1.),.08,trajectory is None)
    return array
