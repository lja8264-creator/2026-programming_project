"""Reference-hold must never run without its coordinator transport."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest,yaml


@pytest.mark.parametrize('merge',[False,True])
def test_hold_and_reference_writer_are_enabled_together(monkeypatch,merge):
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('avoidance_launch',root/'src/morai_bringup/launch/navigation.launch.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    defaults={a.name:''.join(p.text for p in a.default_value)
        for a in module.generate_launch_description().entities if hasattr(a,'default_value')}
    defaults.update(follow_lattice_route='true',inspection_only='false',camera='false',rviz='false',
        merge_enabled=str(merge).lower())
    monkeypatch.setattr(module,'Node',lambda **kw:kw)
    monkeypatch.setattr(module,'get_package_share_directory',lambda name:str(root/'src'/name))
    actions=module.start(SimpleNamespace(launch_configurations=defaults))
    planner=next(a for a in actions if isinstance(a,dict)and a.get('executable')=='lattice_route_planner')
    params={}
    for item in planner['parameters']:
        params.update(item if isinstance(item,dict)else yaml.safe_load(Path(item).read_text()).get('lattice_inspector',{}).get('ros__parameters',{}))
    assert params['avoidance_global_replan_enabled'] is merge
    assert any(isinstance(a,dict)and a.get('executable')=='merge_coordinator'for a in actions)is merge
