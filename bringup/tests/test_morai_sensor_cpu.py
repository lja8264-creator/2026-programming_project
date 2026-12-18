"""Affinity selection/rollback only; tests never alter real process affinity."""
import importlib.util
import json
from pathlib import Path

import pytest

spec=importlib.util.spec_from_file_location('morai_sensor_cpu',Path(__file__).parents[1]/'tools/morai_sensor_cpu.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def samples():
    def one(ticks):
        d={100:dict(name='Simulator.x86_6',start=10,ticks=ticks//2)}
        d.update({t:dict(name='Simulator.x86_6',start=200+(t-200)//2,ticks=ticks)for t in range(200,205)})
        d[210]=dict(name='Job.Worker 0',start=20,ticks=ticks)
        return d
    return [one(t)for t in (0,50,100)]


def test_only_verified_unnamed_five_thread_group_selected():
    assert module.select_group(100,*samples(),.5,100)==list(range(200,205))


def test_loaded_simulator_sensor_startup_spread_is_recognized():
    observations=samples()
    for snapshot in observations:
        for tid,birth in zip(range(200,205),(200,201,203,205,206)):
            snapshot[tid]['start']=birth
    assert module.select_group(100,*observations,.5,100)==list(range(200,205))


@pytest.mark.parametrize('fault',['slow','births','names','extra','pid_reused'])
def test_ambiguous_or_changed_threads_are_untouched(fault):
    a,b,c=samples()
    if fault=='slow':c[200]['ticks']=65
    elif fault=='births':
        for s in (a,b,c):s[200]['start']=190
    elif fault=='names':c[200]['name']='UnityGfxDeviceW'
    elif fault=='extra':
        for s in (a,b,c):s[205]=dict(s[204])
    else:c[100]['start']=11
    assert module.select_group(100,a,b,c,.5,100)==[]


def environment(monkeypatch):
    current=samples()[-1];affinities={t:set(range(16))for t in current}
    monkeypatch.setattr(module,'snapshot',lambda pid:current)
    monkeypatch.setattr(module.os,'sched_getaffinity',lambda tid:set(affinities[tid]))
    monkeypatch.setattr(module.os,'sched_setaffinity',lambda tid,mask:affinities.__setitem__(tid,set(mask)))
    return current,affinities


def test_apply_changes_only_selected_threads_and_saves_undo(monkeypatch,tmp_path):
    current,affinities=environment(monkeypatch);path=tmp_path/'affinity.json'
    record=module.apply_group(100,list(range(200,205)),current,path)
    assert all(affinities[t]=={15}for t in range(200,205))
    assert affinities[100]==set(range(16)) and affinities[210]==set(range(16))
    assert json.loads(path.read_text())==record
    assert all(v['affinity']==list(range(16))for v in record['threads'].values())


def test_partial_failure_rolls_back_without_touching_main(monkeypatch,tmp_path):
    current,affinities=environment(monkeypatch)
    def assign(tid,mask):
        if tid==202 and mask=={15}:raise PermissionError('injected')
        affinities[tid]=set(mask)
    monkeypatch.setattr(module.os,'sched_setaffinity',assign)
    with pytest.raises(PermissionError):module.apply_group(100,list(range(200,205)),current,tmp_path/'state.json')
    assert all(mask==set(range(16))for mask in affinities.values())


def test_restore_skips_reused_process_identity(monkeypatch):
    monkeypatch.setattr(module,'same_process',lambda record:False)
    monkeypatch.setattr(module.os,'sched_setaffinity',lambda *a:pytest.fail('wrong process changed'))
    module.restore(dict(pid=100))
