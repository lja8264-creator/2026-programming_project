"""Follow overrides must reach all guard users after launch parameter merging."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
import yaml


ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('follow',[False,True])
def test_follow_guard_override_is_not_overwritten_by_base_vehicle_policy(monkeypatch,follow):
    spec=importlib.util.spec_from_file_location('follow_guard_launch',ROOT/'src/morai_bringup/launch/navigation.launch.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    defaults={action.name:''.join(part.text for part in action.default_value)
              for action in module.generate_launch_description().entities if hasattr(action,'default_value')}
    defaults.update(follow_lattice_route=str(follow).lower(),inspection_only='false',camera='false',rviz='false')
    monkeypatch.setattr(module,'Node',lambda **kwargs:kwargs)
    monkeypatch.setattr(module,'get_package_share_directory',lambda name:str(ROOT/'src'/name))
    actions=module.start(SimpleNamespace(launch_configurations=defaults))
    base=yaml.safe_load((ROOT/'src/morai_bringup/config/vehicle.yaml').read_text())['vehicle_command_bridge']['ros__parameters']
    overrides=yaml.safe_load((ROOT/'src/morai_bringup/config/lattice_follow.yaml').read_text())['vehicle_command_bridge']['ros__parameters']
    expected={k:overrides.get(k,base[k]) if follow else base[k]
              for k in ('safety_reaction_s','safety_deceleration_mps2','safety_clearance_m')}
    wanted={'vehicle_command_bridge','local_path_executor','lattice_route_planner'} if follow else {'vehicle_command_bridge'}
    found=set()
    for action in actions:
        if not isinstance(action,dict) or action.get('executable') not in wanted:continue
        merged={}
        for parameters in action.get('parameters',[]):
            if isinstance(parameters,dict):merged.update(parameters)
            else:
                values=yaml.safe_load(Path(parameters).read_text()).get(action['executable'],{}).get('ros__parameters',{})
                merged.update(values)
        assert {k:merged[k] for k in expected}==expected
        found.add(action['executable'])
    assert found==wanted


@pytest.mark.parametrize('enabled',[False,True])
def test_braking_switch_reaches_bridge_tracker_and_obstacle_governors(monkeypatch,enabled):
    spec=importlib.util.spec_from_file_location('braking_switch_launch',ROOT/'src/morai_bringup/launch/navigation.launch.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    defaults={a.name:''.join(part.text for part in a.default_value)
              for a in module.generate_launch_description().entities if hasattr(a,'default_value')}
    defaults.update(follow_lattice_route='true',inspection_only='false',camera='false',rviz='false',
                    lattice_enabled='true',emergency_braking_enabled=str(enabled).lower())
    monkeypatch.setattr(module,'Node',lambda **kwargs:kwargs)
    monkeypatch.setattr(module,'get_package_share_directory',lambda name:str(ROOT/'src'/name))
    actions=module.start(SimpleNamespace(launch_configurations=defaults));merged={}
    for action in actions:
        if not isinstance(action,dict):continue
        name=action['executable'];node='lattice_inspector' if name=='lattice_route_planner' else name
        values={}
        for parameters in action.get('parameters',[]):
            if isinstance(parameters,dict):values.update(parameters)
            else:values.update(yaml.safe_load(Path(parameters).read_text()).get(node,{}).get('ros__parameters',{}))
        merged[name]=values
    assert merged['vehicle_command_bridge']['safety_enabled'] is enabled
    assert merged['path_tracker']['safety_enabled'] is enabled
    assert merged['local_path_executor']['nominal_guard_enabled'] is enabled
    assert merged['local_path_executor']['moving_guard_profile_enabled'] is enabled
    assert merged['local_path_executor']['nominal_cap_carry_enabled'] is enabled
    assert merged['lattice_route_planner']['guard_preview_enabled'] is enabled
