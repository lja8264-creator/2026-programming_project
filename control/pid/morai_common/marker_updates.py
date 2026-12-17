"""Replace existing RViz IDs without clearing every marker on each frame."""
def incremental_markers(array, previous=None):
    from visualization_msgs.msg import Marker
    current={(m.ns,m.id) for m in array.markers if m.action==Marker.ADD}
    if previous is None:
        return current
    header=array.markers[0].header if array.markers else None
    array.markers=[m for m in array.markers if m.action!=Marker.DELETEALL]
    for namespace,identifier in sorted(previous-current):
        item=Marker();item.ns=namespace;item.id=identifier;item.action=Marker.DELETE
        if header is not None:item.header=header
        array.markers.append(item)
    return current
