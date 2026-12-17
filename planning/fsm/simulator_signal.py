"""MORAI UDP traffic status decoding and simulator-only signal permissions."""
import struct


def parse_traffic_status(packet):
    if (len(packet) != 48 or packet[:14] != b'#TrafficLight$'
            or struct.unpack_from('<I', packet, 14)[0] != 16 or packet[-2:] != b'\r\n'):
        raise ValueError('Invalid simulator traffic packet')
    index = packet[30:42].rstrip(b'\0').decode('ascii')
    kind, status = struct.unpack_from('<hh', packet, 42)
    if not index or not index.isalnum() or kind not in (0, 1, 2, 100) or status < -1 or (status >= 0 and status & ~53):
        raise ValueError('Invalid simulator traffic fields')
    return dict(signal_id=index, light_type=kind, status=status)


def simulator_permission(value, maneuver, three_lamp_left_on_green=False):
    flags = value['status']
    if flags < 0 or value['light_type'] == 100:
        return 'UNKNOWN', 'SIMULATOR_UNLIT_OR_FLASHING'
    left = 'left' in maneuver and 'unprotected' not in maneuver
    if flags & 4:
        return 'STOP', 'SIMULATOR_YELLOW'
    if left and flags & 32:
        return 'GO', 'SIMULATOR_LEFT_ARROW'
    if flags & 1:
        return 'STOP', 'SIMULATOR_RED'
    if flags & 16:
        if not left:
            return 'GO', 'SIMULATOR_GREEN'
        if value['light_type'] == 0 and three_lamp_left_on_green:
            return 'GO', 'SIMULATOR_THREE_LAMP_GREEN'
        return 'STOP', 'WAIT_LEFT_ARROW'
    return 'STOP', 'WAIT_GREEN'
