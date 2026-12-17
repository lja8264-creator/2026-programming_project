"""MORAI parking packets and strict guarded-road proxy validation. No sockets."""
import math
import struct


def parking_packet(speed,steering,gear,stop,packet_length,max_steer=math.radians(36.25),speed_limit_mps=5./3.6):
    if (not all(math.isfinite(v) for v in [speed,steering,max_steer]) or
            not 0<speed_limit_mps<=10./3.6 or not 0<=speed<=speed_limit_mps or gear not in (1,2,3,4) or packet_length not in (181,245) or
            max_steer<=0 or abs(steering)>max_steer+1e-6 or gear in (1,3) and not stop):
        raise ValueError('Invalid low-speed parking command')
    # The simulator velocity loop requires a signed target even with R gear.
    velocity=0. if stop else speed*3.6*(-1 if gear==2 else 1)
    payload=struct.pack('<BBBfffff',2,gear,1 if stop else 2,velocity,
                        0.,0.,1. if stop else 0.,-steering/max_steer)
    if packet_length==245:payload+=struct.pack('<f',0.)
    return b'#MoraiCtrlCmd$'+struct.pack('<I',len(payload))+bytes(12)+payload+b'\r\n'


def valid_road_packet(packet):
    if len(packet) not in (55,59) or not packet.startswith(b'#MoraiCtrlCmd$') or packet[-2:]!=b'\r\n':return False
    if struct.unpack_from('<I',packet,14)[0]!=len(packet)-32:return False
    mode,gear,kind,speed,acceleration,throttle,brake,steering=struct.unpack_from('<BBBfffff',packet,30)
    return (mode==2 and gear==4 and kind in (1,2,3) and
            all(math.isfinite(x) for x in [speed,acceleration,throttle,brake,steering]) and
            0<=speed<=50.1 and -5<=acceleration<=3 and 0<=throttle<=1 and 0<=brake<=1 and abs(steering)<=1.)
