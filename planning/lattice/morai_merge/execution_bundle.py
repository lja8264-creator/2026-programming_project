"""One immutable coordinator proposal and occupancy snapshot per DDS message."""
import base64,json
from rclpy.serialization import serialize_message,deserialize_message
from vehicle_state_interface_msgs.msg import LocalPlan,TrackedObstacles


def pack_bundle(plan,objects):
    return json.dumps(dict(schema=1,plan=base64.b64encode(serialize_message(plan)).decode('ascii'),
        objects=base64.b64encode(serialize_message(objects)).decode('ascii')),separators=(',',':'))


def unpack_bundle(text):
    try:
        if not isinstance(text,str)or len(text)>2_000_000:raise ValueError()
        value=json.loads(text)
        if not isinstance(value,dict)or value.get('schema')!=1:raise ValueError()
        plan=deserialize_message(base64.b64decode(value['plan'],validate=True),LocalPlan)
        objects=deserialize_message(base64.b64decode(value['objects'],validate=True),TrackedObstacles)
        if plan.map_id!=objects.map_id or plan.header.frame_id!=objects.header.frame_id:raise ValueError()
        return plan,objects
    except Exception as error:
        raise ValueError('INVALID_MERGE_EXECUTION_BUNDLE')from error
