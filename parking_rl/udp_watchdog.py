"""Independent, fail-latched MORAI UDP sender. No ROS, policies, or learning."""
import math
import multiprocessing as mp
from pathlib import Path
import json
import socket
import time

HEARTBEAT_S=.4

def validate_speed_limit(speed_limit_mps):
    if not math.isfinite(speed_limit_mps) or not 0<speed_limit_mps<=3./3.6:
        raise ValueError('Invalid frozen parking speed limit')
    return float(speed_limit_mps)


def validate_steering_limit(max_steer_rad):
    if not math.isfinite(max_steer_rad) or not 0<max_steer_rad<1.4:
        raise ValueError('Invalid parking front-wheel steering limit')
    return float(max_steer_rad)


def sender(connection,address,log_path,heartbeat_s=HEARTBEAT_S,speed_limit_mps=.5,max_steer_rad=math.radians(36.25)):
    from morai_camera.parking_transport import parking_packet
    speed_limit_mps=validate_speed_limit(speed_limit_mps)
    max_steer_rad=validate_steering_limit(max_steer_rad)
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);armed=False;fault=False;latest=None;expiry=0.;shutdown=None;sent=0
    stream=Path(log_path).open('w');connection.send(dict(ready=True))
    try:
        while True:
            now=time.monotonic()
            while shutdown is None:
                try:
                    if not connection.poll():break
                    message=connection.recv()
                except (EOFError,OSError):
                    fault=True;shutdown=now+1.;break
                if message.get('shutdown'):
                    shutdown=now+1.;break
                try:
                    speed=float(message['speed']);steer=float(message['steer']);gear=int(message['gear']);stop=bool(message['stop']);deadline=float(message['deadline'])
                    if not all(math.isfinite(x) for x in (speed,steer,deadline)) or speed<0 or speed>speed_limit_mps or gear not in (1,2,4) or not now<deadline<=now+heartbeat_s+.05:
                        raise ValueError('Invalid or expired sender command')
                    packet=parking_packet(speed,steer,gear,stop,245,max_steer=max_steer_rad,speed_limit_mps=speed_limit_mps)
                    latest=dict(speed=speed,steer=steer,gear=gear,stop=stop,packet=packet);expiry=deadline;armed=True
                    try:connection.send(dict(ack_monotonic_s=now))
                    except (EOFError,OSError):fault=True;shutdown=now+1.
                except (KeyError,ValueError,TypeError,OverflowError) as exc:
                    fault=True
                    try:connection.send(dict(fault='INVALID_SENDER_COMMAND: '+str(exc)))
                    except (OSError,EOFError):shutdown=now+1.
            if armed and shutdown is None and now>=expiry and not fault:
                fault=True
                try:connection.send(dict(fault='COMMAND_HEARTBEAT_TIMEOUT'))
                except (OSError,EOFError):shutdown=now+1.
            if armed:
                brake=fault or shutdown is not None or latest['stop']
                packet=parking_packet(0. if brake else latest['speed'],latest['steer'],latest['gear'],brake,245,max_steer=max_steer_rad,speed_limit_mps=speed_limit_mps)
                sock.sendto(packet,address);sent+=1
                stream.write(json.dumps(dict(monotonic_s=now,brake=brake,speed_mps=0. if brake else latest['speed'],steering_rad=latest['steer'],gear=latest['gear'],watchdog_fault=fault,max_steer_rad=max_steer_rad))+'\n');stream.flush()
            if shutdown is not None and (not armed or now>=shutdown):break
            time.sleep(.02)
    finally:
        sock.close();stream.close();connection.close()


class WatchdogSender:
    def __init__(self,address,log_path,speed_limit_mps=.5,max_steer_rad=math.radians(36.25)):
        self.speed_limit_mps=validate_speed_limit(speed_limit_mps)
        self.max_steer_rad=validate_steering_limit(max_steer_rad)
        self.address=address;self.log_path=Path(log_path);self.last=None;self.first_sent=None;self.last_ack=time.monotonic();self.fallback_packets=0;self.fault=None
        context=mp.get_context('spawn');self.connection,child=context.Pipe()
        self.process=context.Process(target=sender,args=(child,address,str(log_path),HEARTBEAT_S,self.speed_limit_mps,self.max_steer_rad),daemon=False);self.process.start();child.close()
        if not self.connection.poll(8.):
            self.process.terminate();self.process.join();self.connection.close()
            raise RuntimeError('UDP watchdog failed to start')
        if not self.connection.recv().get('ready'):raise RuntimeError('UDP watchdog not ready')
    def emergency_brake(self):
        if self.last is None:return
        from morai_camera.parking_transport import parking_packet
        steer,gear=self.last;packet=parking_packet(0.,steer,gear,True,245,max_steer=self.max_steer_rad,speed_limit_mps=self.speed_limit_mps)
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
            for _ in range(3):sock.sendto(packet,self.address);self.fallback_packets+=1
        with self.log_path.with_name('emergency_udp.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(monotonic_s=time.monotonic(),brake=True,speed_mps=0.,gear=gear,packets=3))+'\n')
    def send(self,speed,steer,gear,stop):
        if self.fault and not stop:
            self.emergency_brake();raise RuntimeError('Latched UDP sender fault: '+str(self.fault))
        if not self.process.is_alive():
            self.emergency_brake();raise RuntimeError('UDP watchdog process exited')
        try:
            while self.connection.poll():
                reply=self.connection.recv()
                if reply.get('fault'):
                    self.fault=reply['fault']
                    if not stop:self.emergency_brake();raise RuntimeError(str(reply))
                if 'ack_monotonic_s' in reply:self.last_ack=reply['ack_monotonic_s']
        except (OSError,EOFError) as exc:
            self.emergency_brake();raise RuntimeError('UDP sender connection lost') from exc
        now=time.monotonic()
        if not stop and self.first_sent is not None and now-self.first_sent>HEARTBEAT_S+.1 and now-self.last_ack>HEARTBEAT_S:
            self.fault='UDP sender acknowledgement timeout';self.emergency_brake();raise RuntimeError(self.fault)
        try:self.connection.send(dict(speed=abs(speed),steer=steer,gear=gear,stop=stop,deadline=time.monotonic()+HEARTBEAT_S))
        except (OSError,EOFError) as exc:
            self.emergency_brake();raise RuntimeError('UDP sender connection lost') from exc
        self.last=(steer,gear)
        if self.first_sent is None:self.first_sent=now;self.last_ack=now
    def close(self):
        if self.process.is_alive():
            try:self.connection.send(dict(shutdown=True))
            except (BrokenPipeError,EOFError,OSError):pass
            self.process.join(3.)
        self.connection.close()
        if self.process.is_alive():
            self.emergency_brake();self.process.kill();self.process.join(1.)
            raise RuntimeError('UDP watchdog did not finish its braking shutdown')
