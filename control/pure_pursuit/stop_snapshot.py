"""Bounded asynchronous evidence for execution-path revocations, no commands."""
import json,time
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class StopSnapshots:
    def __init__(self,directory,capacity=12,convert=None):
        if not 1<=capacity<=32:raise ValueError('Invalid stop snapshot capacity')
        self.directory=Path(directory).expanduser();self.capacity=capacity;self.convert=convert
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='path_stop_evidence')
        self.future=None;self.sequence=0;self.last_error=None

    def submit(self,payload):
        if self.future is not None:
            if not self.future.done():return False
            try:self.future.result();self.last_error=None
            except Exception as error:self.last_error=str(error)
        sequence=self.sequence;self.sequence+=1
        self.future=self.pool.submit(self._write,sequence,payload)
        return True

    def _write(self,sequence,payload):
        if self.convert is None:
            from rosidl_runtime_py.convert import message_to_ordereddict
            convert=message_to_ordereddict
        else:convert=self.convert
        data=dict(format='execution-stop-v1',sequence=sequence,captured_at_unix=payload['captured_at_unix'],
            config=payload['config'],status=payload['status'],feedback=payload.get('feedback'),
            messages={k:convert(v)if v is not None else None for k,v in payload['messages'].items()})
        route=payload.get('route')
        if route is not None:
            data['route']=dict(header=convert(route.header),map_id=route.map_id,link_ids=list(route.link_ids),
                xy=[[p.pose.position.x,p.pose.position.y]for p in route.poses])
        def plain(value):
            if isinstance(value,array):return list(value)
            if hasattr(value,'tolist'):return value.tolist()
            raise TypeError(type(value).__name__)
        encoded=json.dumps(data,default=plain,allow_nan=False)
        if len(encoded.encode())>8*1024*1024:raise ValueError('Stop evidence exceeds 8MiB bound')
        self.directory.mkdir(parents=True,exist_ok=True)
        path=self.directory/f'incident-{sequence%self.capacity:02d}.json';temporary=path.with_suffix('.json.tmp')
        temporary.write_text(encoded+'\n');temporary.replace(path)
        return str(path)

    def close(self):self.pool.shutdown(wait=False,cancel_futures=True)
