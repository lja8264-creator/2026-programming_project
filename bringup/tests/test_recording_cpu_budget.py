"""Recording limits are scoped to the recorder; tests use fake OS calls only."""
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('recording_budget', Path(__file__).parents[1] / 'tools/recording_cpu_budget.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_only_exact_gnome_screencast_service_matches():
    assert module.recorder_command(['/usr/bin/gjs', '-m', module.RECORDER])
    assert not module.recorder_command(['/usr/bin/gjs', '-m', '/unrelated/program.js'])
    assert not module.recorder_command(['bash', '-c', module.RECORDER])
    assert not module.recorder_command(['/Simulator.x86_64'])


def test_project_detection_ignores_shell_command_text_and_unrelated_app():
    assert module.project_command(['/usr/bin/python3', str(module.ROOT / 'experiments/camera1_center_follow/runner.py')])
    assert not module.project_command(['bash', '-c', 'python3 ' + str(module.ROOT / 'run_lattice_follow.sh')])
    assert not module.project_command(['python3', '/other/app.py'])
    assert not module.project_command(['python3', str(module.ROOT / 'tools/recording_cpu_budget.py'), 'watch'])


def fake_os(monkeypatch):
    births = {100: 10, 101: 11}
    masks = {100: set(range(16)), 101: set(range(16))}
    monkeypatch.setattr(module, 'identity', lambda pid: births.get(pid))
    monkeypatch.setattr(module.os, 'sched_getaffinity', lambda tid: set(masks[tid]))
    monkeypatch.setattr(module.os, 'sched_setaffinity', lambda tid, mask: masks.__setitem__(tid, set(mask)))
    monkeypatch.setattr(module.Path, 'iterdir', lambda self: iter(Path(f'/proc/100/task/{tid}') for tid in masks))
    return births, masks


def test_limit_and_restore_include_new_workers(monkeypatch):
    births, masks = fake_os(monkeypatch)
    budget = module.Budget(); budget.limit(100)
    assert all(mask == {0, 1, 2, 3} for mask in masks.values())
    births[102] = 12; masks[102] = {0, 1, 2, 3}
    budget.limit(100); budget.restore()
    assert all(mask == set(range(16)) for mask in masks.values())


@pytest.mark.parametrize('change', ['process_reused', 'thread_reused', 'manual_mask', 'manual_subset'])
def test_restore_respects_identity_and_later_changes(monkeypatch, change):
    births, masks = fake_os(monkeypatch)
    budget = module.Budget(); budget.limit(100)
    if change == 'process_reused': births[100] += 1
    elif change == 'thread_reused': births[101] += 1
    elif change == 'manual_mask': masks[101] = {8, 9}
    else: masks[101] = {1}
    budget.restore()
    if change == 'process_reused': assert masks[100] == {0, 1, 2, 3}
    elif change == 'thread_reused': assert masks[101] == {0, 1, 2, 3}
    elif change == 'manual_mask': assert masks[101] == {8, 9}
    else: assert masks[101] == {1}
