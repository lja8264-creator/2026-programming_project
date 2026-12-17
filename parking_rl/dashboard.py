"""Read-only episode exporter: one reward_avg tag, no changes to the learner.

Training: SB3 Monitor's completed returns, every episode, last-50 mean.
Evaluation: real validation returns, last-50 mean, one point per checkpoint.
"""
import argparse
from collections import deque
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import sqlite3
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

TAG='reward_avg'
WINDOW=50


def read_json(path):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return None  # source writer may be mid-write


class EventSink:
    def __init__(self,path):
        self.path=Path(path);self.writer=None;self.existing={}
        if self.path.exists():
            accumulator=EventAccumulator(str(self.path),size_guidance={'scalars':0});accumulator.Reload()
            tags=accumulator.Tags()['scalars']
            if set(tags)-{TAG}:raise ValueError(f'Unexpected tags in dedicated dashboard: {tags}')
            if TAG in tags:
                events=accumulator.Scalars(TAG)
                self.existing={event.step:event.value for event in events}
                if len(events)!=len(self.existing):raise ValueError('Duplicate existing dashboard steps; use a new dashboard folder')
        self.last=max(self.existing,default=-1)

    def add(self,step,value,wall_time):
        if step in self.existing:
            if not math.isclose(value,self.existing[step],rel_tol=1e-6,abs_tol=1e-5):
                raise ValueError(f'Existing event differs from actual source at step {step}')
            return
        if step<=self.last:raise ValueError('Missing or out-of-order historical event; original files were left unchanged')
        if self.writer is None:self.writer=EventFileWriter(str(self.path),flush_secs=1)
        self.writer.add_event(Event(wall_time=wall_time,step=step,
            summary=Summary(value=[Summary.Value(tag=TAG,simple_value=value)])))
        self.existing[step]=value;self.last=step

    def flush(self):
        if self.writer is not None:self.writer.flush()

    def close(self):
        if self.writer is not None:self.writer.close()


class RewardStream:
    def __init__(self,name,db,path):
        self.name=name;self.db=db;self.window=deque(maxlen=WINDOW);self.count=0
        self.last_episode_step=-1;self.sink=EventSink(path)

    def episode(self,source_id,step,model_step,reward,wall_time):
        reward=float(reward)
        if not math.isfinite(reward):raise ValueError('Nonfinite actual episode reward')
        if step<self.last_episode_step:raise ValueError('Episode steps are not monotonic')
        self.last_episode_step=step;self.window.append(reward);self.count+=1
        average=math.fsum(self.window)/len(self.window)
        values=(step,model_step,reward,average,len(self.window))
        old=self.db.execute('SELECT step,model_step,reward,average,window_count FROM episodes WHERE stream=? AND source_id=?',
                            (self.name,source_id)).fetchone()
        if old is not None:
            if old!=values:raise ValueError(f'Previously exported source episode changed: {source_id}')
        else:
            self.db.execute('INSERT INTO episodes VALUES (?,?,?,?,?,?,?,?)',
                (self.name,source_id,*values,wall_time))
        return average

    def point(self,step,model_step,wall_time):
        if not self.window:return
        average=math.fsum(self.window)/len(self.window)
        old=self.db.execute('SELECT average,episode_count,wall_time FROM points WHERE stream=? AND step=?',
                            (self.name,step)).fetchone()
        if old is not None:
            if old[:2]!=(average,self.count):raise ValueError('Conflicting checkpoint point')
            wall_time=old[2]
        else:
            self.db.execute('INSERT INTO points VALUES (?,?,?,?,?,?,?)',
                (self.name,step,model_step,average,self.count,len(self.window),wall_time))
        self.sink.add(step,average,wall_time)


class MonitorCursor:
    def __init__(self,path):
        self.path=Path(path);self.offset=0;self.header=None;self.t_start=None;self.count=0;self.steps=0

    def rows(self):
        if not self.path.exists():return
        if self.path.stat().st_size<self.offset:raise ValueError(f'Monitor was truncated: {self.path}')
        with self.path.open() as stream:
            stream.seek(self.offset)
            while True:
                line=stream.readline()
                if not line or not line.endswith('\n'):break
                self.offset=stream.tell()
                if line.startswith('#'):
                    self.t_start=float(json.loads(line[1:])['t_start']);continue
                if self.header is None:
                    self.header=next(csv.reader([line]))
                    if not {'r','l','t'}<=set(self.header):raise ValueError('Invalid SB3 Monitor header')
                    continue
                values=next(csv.reader([line]))
                if len(values)!=len(self.header):raise ValueError('Malformed completed Monitor row')
                row=dict(zip(self.header,values));length=int(row['l'])
                if length<=0 or self.t_start is None:raise ValueError('Invalid Monitor episode')
                self.count+=1;self.steps+=length
                yield self.count,self.steps,float(row['r']),self.t_start+float(row['t'])


class DashboardExporter:
    def __init__(self,source,logdir):
        self.source=Path(source).resolve();self.root=Path(logdir).resolve()
        if not self.source.is_dir():raise ValueError('Learning source directory does not exist')
        self.root.mkdir(parents=True,exist_ok=True);self.lock=(self.root/'.writer.lock').open('a+')
        try:fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close();raise RuntimeError('A dashboard exporter already owns this log folder')
        self.db=None;self.streams={};self.cursors={};self.finalized=set();self.eval_seen=set();self.closed=False
        self.metadata_cache={};self.completed_cache={}
        try:
            manifest=dict(source=str(self.source),window=WINDOW,tag=TAG,format=1)
            binding=self.root/'dashboard_source.json';old=read_json(binding)
            if binding.exists() and old!=manifest:raise ValueError('Dashboard belongs to a different source/configuration; use a separate logdir')
            if not binding.exists():binding.write_text(json.dumps(manifest,indent=2)+'\n')
            self.db=sqlite3.connect(self.root/'reward_ledger.sqlite3')
            self.db.execute('CREATE TABLE IF NOT EXISTS episodes(stream TEXT,source_id TEXT,step INTEGER,model_step INTEGER,reward REAL,average REAL,window_count INTEGER,wall_time REAL,PRIMARY KEY(stream,source_id))')
            self.db.execute('CREATE TABLE IF NOT EXISTS points(stream TEXT,step INTEGER,model_step INTEGER,average REAL,episode_count INTEGER,window_count INTEGER,wall_time REAL,PRIMARY KEY(stream,step))')
            for name in ('train','eval'):
                self.streams[name]=RewardStream(name,self.db,self.root/self.source.name/name)
        except Exception:
            self.close();raise

    def evaluation(self,path,result,step,model_step,batch_id):
        if batch_id in self.eval_seen:return
        episodes=result.get('episodes',[])
        if not episodes:return  # no invented evaluation point
        stream=self.streams['eval'];wall_time=path.stat().st_mtime
        for number,episode in enumerate(episodes,1):
            stream.episode(f'{batch_id}#{number}',step,model_step,episode['reward'],wall_time)
        stream.point(step,model_step,wall_time);self.eval_seen.add(batch_id)

    def scan(self):
        auto=(self.source/'controller_config.yaml').exists()
        if (self.source/'initial/metadata.json').exists():directories=[self.source]
        else:directories=sorted(self.source.glob('round_[0-9]*'),key=lambda p:int(p.name.split('_')[-1]))
        previous_end=None
        for index,directory in enumerate(directories):
            meta=self.metadata_cache.get(directory)
            if meta is None:
                meta=read_json(directory/'initial/metadata.json')
                if meta is not None:self.metadata_cache[directory]=meta
            if meta is None:break
            model_start=int(meta['timesteps']);plot_start=model_start if previous_end is None else max(model_start,previous_end)
            if index==0 and auto and 'baseline_profile_0' not in self.eval_seen:
                path=self.source/'baseline_profile_0.json';result=read_json(path)
                if result is not None:self.evaluation(path,result,plot_start,model_start,'baseline_profile_0')
            relative='session' if directory==self.source else directory.name
            cursor=self.cursors.setdefault(relative,MonitorCursor(directory/'episodes.csv.monitor.csv'))
            if relative not in self.finalized:
                for ordinal,local_steps,reward,wall_time in cursor.rows():
                    step=plot_start+local_steps;model_step=model_start+local_steps
                    stream=self.streams['train']
                    stream.episode(f'{relative}/monitor#{ordinal}',step,model_step,reward,wall_time)
                    stream.point(step,model_step,wall_time)
            completed=self.completed_cache.get(directory)
            if completed is None:
                benchmark=read_json(directory/'benchmark.json')
                final=read_json(directory/'final/metadata.json')
                completed=int(benchmark['environment_steps']) if benchmark else int(final['timesteps'])-model_start if final else None
                if completed is not None:self.completed_cache[directory]=completed
            if completed is not None:
                if completed<cursor.steps:raise ValueError('Completed episode lengths exceed actual training steps')
                previous_end=plot_start+completed;self.finalized.add(relative)
            if auto:
                path=directory/'auto_validation.json';batch_id=f'{relative}/auto_validation'
                result=read_json(path) if batch_id not in self.eval_seen else None
                if result is not None and completed is not None:
                    self.evaluation(path,result,previous_end,model_start+completed,batch_id)
            else:
                path=directory/'validation.json';results=read_json(path)
                for number,result in enumerate(results or []):
                    model_step=int(result['timesteps']);step=plot_start+model_step-model_start
                    self.evaluation(path,result,step,model_step,f'{relative}/validation#{number}')
            if completed is None:break  # do not invent unlogged transitions to bridge rounds
        self.db.commit()
        for stream in self.streams.values():stream.sink.flush()
        stats={name:dict(episodes=stream.count,points=len(stream.sink.existing),last_step=stream.sink.last)
               for name,stream in self.streams.items()}
        self.state('watching',streams=stats)
        return stats

    def state(self,phase,**extra):
        data=dict(phase=phase,pid=os.getpid(),source=str(self.source),tag=TAG,window=WINDOW,updated_at=time.time(),**extra)
        temp=self.root/'dashboard_state.tmp';temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(self.root/'dashboard_state.json')

    def close(self):
        if self.closed:return
        self.closed=True
        for stream in self.streams.values():stream.sink.close()
        if self.db is not None:self.db.close()
        fcntl.flock(self.lock,fcntl.LOCK_UN);self.lock.close()


def verify_dashboard(logdir):
    """Verify a consistent ledger snapshot against source returns and real events."""
    root=Path(logdir).resolve();binding=read_json(root/'dashboard_source.json')
    if binding is None:raise ValueError('No dashboard source manifest')
    source=Path(binding['source']);cache={};report=dict(tag=TAG,window=WINDOW,source=str(source),streams={})
    with sqlite3.connect(f'file:{root}/reward_ledger.sqlite3?mode=ro',uri=True) as db:
        db.execute('BEGIN')
        for name in ('train','eval'):
            episodes=db.execute('SELECT source_id,step,model_step,reward,average,window_count FROM episodes WHERE stream=? ORDER BY rowid',(name,)).fetchall()
            points=db.execute('SELECT step,average,episode_count,window_count FROM points WHERE stream=? ORDER BY step',(name,)).fetchall()
            window=deque(maxlen=WINDOW)
            for source_id,step,model_step,reward,average,count in episodes:
                key,ordinal=source_id.rsplit('#',1);ordinal=int(ordinal)
                if key not in cache:
                    if key.endswith('/monitor'):
                        directory=source if key.startswith('session/') else source/key.split('/')[0]
                        with (directory/'episodes.csv.monitor.csv').open() as stream:
                            lines=[line for line in stream if line.endswith('\n') and not line.startswith('#')]
                        rows=list(csv.DictReader(lines));start=int(read_json(directory/'initial/metadata.json')['timesteps'])
                        cumulative=0;actual=[]
                        for row in rows:
                            cumulative+=int(row['l']);actual.append((float(row['r']),start+cumulative))
                        cache[key]=actual
                    else:
                        if key=='baseline_profile_0':result=read_json(source/'baseline_profile_0.json')
                        elif '/validation#' in key:
                            prefix,index=key.rsplit('/validation#',1)
                            result=read_json((source if prefix=='session' else source/prefix)/'validation.json')[int(index)]
                        else:result=read_json(source/(key+'.json'))
                        cache[key]=[(float(row['reward']),None) for row in result['episodes']]
                actual_reward,actual_step=cache[key][ordinal-1]
                if reward!=actual_reward or (actual_step is not None and actual_step!=model_step):
                    raise ValueError(f'Ledger differs from actual source: {source_id}')
                window.append(reward);expected=math.fsum(window)/len(window)
                if average!=expected or count!=len(window):raise ValueError('Incorrect actual last-50 mean')
            if any(a[0]>=b[0] for a,b in zip(points,points[1:])):raise ValueError('Non-monotonic point steps')
            for step,average,count,window_count in points:
                if average!=episodes[count-1][4] or window_count!=min(WINDOW,count):raise ValueError('Point does not match its episode window')
            if name=='train' and len(points)!=len(episodes):raise ValueError('A completed training episode is missing its point')
            if points:
                accumulator=EventAccumulator(str(root/source.name/name),size_guidance={'scalars':0})
                for attempt in range(10):
                    accumulator.Reload();tags=accumulator.Tags()['scalars']
                    if set(tags)-{TAG}:raise ValueError('Unexpected dashboard scalar tag')
                    events=accumulator.Scalars(TAG) if TAG in tags else []
                    event_map={event.step:event.value for event in events}
                    if len(events)!=len(event_map):raise ValueError('Duplicate event steps')
                    if all(step in event_map for step,_,_,_ in points):break
                    time.sleep(.1)  # exporter may be flushing the most recent point
                for step,average,_,_ in points:
                    if step not in event_map or not math.isclose(average,event_map[step],rel_tol=1e-6,abs_tol=1e-5):
                        raise ValueError('TensorBoard event differs from the actual mean')
            report['streams'][name]=dict(real_episodes=len(episodes),points=len(points),
                first_step=points[0][0] if points else None,last_step=points[-1][0] if points else None,
                last_reward_avg=points[-1][1] if points else None,source_rewards_verified=True,last_50_verified=True,
                monotonic_steps=True,event_values_verified=True)
    return report


def run_dashboard(source,logdir,once=False,poll_seconds=1.):
    if poll_seconds<=0:raise ValueError('--poll-seconds must be positive')
    exporter=DashboardExporter(source,logdir)
    try:
        while True:
            stats=exporter.scan()
            if once:
                exporter.state('snapshot_complete',streams=stats);print(json.dumps(stats,indent=2));break
            time.sleep(poll_seconds)
    except KeyboardInterrupt:exporter.state('stopped',reason='Exporter interrupted; learner untouched')
    except Exception as error:
        exporter.state('failed',error=str(error));raise
    finally:exporter.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='rear_parking/runs/parking_paint_v2_ongoing')
    parser.add_argument('--logdir',default='logs/parking_dashboard')
    parser.add_argument('--verify',action='store_true',help='Read-only verification; safe while exporter is running')
    parser.add_argument('--once',action='store_true');parser.add_argument('--poll-seconds',type=float,default=1.)
    args=parser.parse_args()
    if args.verify:print(json.dumps(verify_dashboard(args.logdir),indent=2));return
    run_dashboard(args.source,args.logdir,args.once,args.poll_seconds)


if __name__=='__main__':main()
