"""Copy Camera-5 packets at the existing labeler's receive boundary.

The labeler's source/models and original UDP timestamp remain unchanged.
Only this optional wrapper is loaded around the existing program.
"""
import argparse,json,os,runpy,signal,socket,struct,subprocess,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
LABELER=ROOT/'external/MORAI_LABELING_FINAL/LABELING_FINAL.py'
RECORD=ROOT/'.camera5_share.pid'
MAGIC=b'C5TP'


def timestamp(ancillary):
    for level,kind,data in ancillary:
        if level==socket.SOL_SOCKET and kind==getattr(socket,'SO_TIMESTAMPNS',35)and len(data)>=16:
            sec,ns=struct.unpack('qq',data[:16]);return sec+ns/1e9
    return time.time()


def mirroring_socket_class(original,tap,source_port):
    class MirroringSocket(original):
        def recvmsg(self,*args,**kwargs):
            data,ancillary,flags,address=super().recvmsg(*args,**kwargs)
            if self.type&socket.SOCK_DGRAM and self.getsockname()[1]==source_port:
                try:tap.sendto(MAGIC+struct.pack('<d',timestamp(ancillary))+data,('127.0.0.1',tap.destination_port))
                except (BlockingIOError,OSError):pass
            return data,ancillary,flags,address
    return MirroringSocket


def port_free(port):
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM)as s:
        try:s.bind(('0.0.0.0',port));return True
        except OSError:return False


def ticks(pid):return Path(f'/proc/{pid}/stat').read_text().split()[21]


def shared_running(tap_port):
    try:
        r=json.loads(RECORD.read_text())
        parts=[x.decode('utf-8','ignore')for x in Path(f'/proc/{r["pid"]}/cmdline').read_bytes().split(b'\0')if x]
        me=os.path.realpath(__file__)
        return r['tap_port']==tap_port and ticks(r['pid'])==r['start_ticks']and any(os.path.realpath(x)==me for x in parts)
    except (OSError,KeyError,ValueError):return False


def ensure(tap_port):
    if shared_running(tap_port):return
    matches=[];target=os.path.realpath(LABELER)
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid():continue
            parts=[x.decode()for x in (proc/'cmdline').read_bytes().split(b'\0')if x]
            idx=next((i for i,x in enumerate(parts)if os.path.realpath(x)==target),None)
            if idx is not None:matches.append((int(proc.name),parts,idx))
        except (OSError,UnicodeError):continue
    if not matches:
        if port_free(9202):return # User has closed the labeler; use direct Camera-5 input.
        raise RuntimeError('UDP 9202 is owned by an unknown program; cannot share it')
    if len(matches)!=1:raise RuntimeError('More than one labeler process; refuse ambiguous restart')
    if not port_free(tap_port):raise RuntimeError(f'Camera-5 tap port {tap_port} is occupied')
    pid,cmd,index=matches[0];extra=cmd[index+1:]
    original_env={k.decode():v.decode()for item in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')if item
        for k,v in [item.split(b'=',1)]}
    for i,value in enumerate(extra):
        if value=='--port'and extra[i+1]!='9202':raise RuntimeError('Labeler is using a different source port')
    identity=ticks(pid)
    os.kill(pid,signal.SIGINT)
    until=time.monotonic()+12
    while time.monotonic()<until:
        try:
            if ticks(pid)!=identity:break
        except OSError:break
        time.sleep(.1)
    if not port_free(9202):raise RuntimeError('Labeler did not release UDP 9202')
    logs=HERE/'logs';logs.mkdir(exist_ok=True)
    with (logs/'camera5_shared_labeling.log').open('a')as log:
        child=subprocess.Popen([cmd[0],str(Path(__file__).resolve()),'run-labeler','--tap-port',str(tap_port),'--',*extra],
            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=original_env)
    until=time.monotonic()+30
    while time.monotonic()<until:
        if child.poll()is not None:
            with (logs/'camera5_shared_labeling.log').open('a')as log:
                subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=original_env)
            raise RuntimeError('Shared labeler exited; restored original program. See camera5_shared_labeling.log')
        if shared_running(tap_port)and not port_free(9202):return
        time.sleep(.2)
    raise RuntimeError('Shared labeler is still loading; inspect camera5_shared_labeling.log')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['ensure','run-labeler'])
    parser.add_argument('--tap-port',type=int,default=9213);args,remaining=parser.parse_known_args()
    if not 1024<=args.tap_port<=65535 or args.tap_port in (9093,9094,9202):parser.error('Invalid camera tap port')
    if args.mode=='ensure':ensure(args.tap_port);return
    original=socket.socket
    class Tap(original):pass
    tap=Tap(socket.AF_INET,socket.SOCK_DGRAM);tap.destination_port=args.tap_port;tap.setblocking(False)
    socket.socket=mirroring_socket_class(original,tap,9202)
    RECORD.write_text(json.dumps(dict(pid=os.getpid(),start_ticks=ticks(os.getpid()),tap_port=args.tap_port)))
    sys.path.insert(0,str(LABELER.parent));sys.argv=[str(LABELER),*(remaining[1:]if remaining[:1]==['--']else remaining)]
    try:runpy.run_path(str(LABELER),run_name='__main__')
    finally:
        socket.socket=original;tap.close()
        try:
            if json.loads(RECORD.read_text())['pid']==os.getpid():RECORD.unlink()
        except (OSError,ValueError,KeyError):pass


if __name__=='__main__':main()
