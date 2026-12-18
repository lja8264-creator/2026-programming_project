"""Relax extra clearance consistently, retaining physical-body collisions."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest,yaml
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.candidate_collision import candidate_obstacle_hits


class WideRoad:
    def contains(self,body,yaw):return bool((abs(body[:,:,1])<10.).all())


@pytest.mark.parametrize('merge',[False,True])
def test_launch_uses_same_margin_for_color_selection_and_execution(monkeypatch,merge):
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('margin_launch',root/'src/morai_bringup/launch/navigation.launch.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    defaults={a.name:''.join(p.text for p in a.default_value)
        for a in module.generate_launch_description().entities if hasattr(a,'default_value')}
    defaults.update(follow_lattice_route='true',inspection_only='false',camera='false',rviz='false',merge_enabled=str(merge).lower())
    monkeypatch.setattr(module,'Node',lambda **kw:kw)
    monkeypatch.setattr(module,'get_package_share_directory',lambda name:str(root/'src'/name))
    actions=module.start(SimpleNamespace(launch_configurations=defaults))
    roles={'lattice_route_planner':'lattice_inspector','local_path_executor':'local_path_executor',
        'merge_path_executor':'local_path_executor','merge_coordinator':'merge_advisor'}
    found=set()
    for action in actions:
        if not isinstance(action,dict)or action.get('executable')not in roles:continue
        role=roles[action['executable']];values={}
        for item in action['parameters']:
            values.update(item if isinstance(item,dict)else yaml.safe_load(Path(item).read_text()).get(role,{}).get('ros__parameters',{}))
        assert values['margin']==.10
        assert (values['front'],values['rear'],values['half_width'])==(3.5,1.2,1.05)
        if role!='merge_advisor':assert values['obstacle_follow_gap_m']==2.5
        found.add(role)
    assert found==({'lattice_inspector','local_path_executor','merge_advisor'}if merge else {'lattice_inspector','local_path_executor'})


@pytest.mark.parametrize('edge,physically_blocked',[(1.36,False),(.95,True)])
def test_small_extra_gap_opens_but_physical_body_overlap_stays_blocked(edge,physically_blocked):
    ref=np.c_[np.arange(0.,60.25,.25),np.zeros(241)];pose=np.zeros(4)
    obstacle=dict(id=1,center=np.array([20.,edge+.5,1.]),size=np.array([2.,1.,1.5]),yaw=0.,extra_padding=.15,
        polygon=np.array([[19.,edge],[21.,edge],[21.,edge+1.],[19.,edge+1.]]))
    outputs=[]
    for margin in (.25,.10):
        cfg=InspectionConfig(margin=margin);core=LocalRouteSelector(ref,WideRoad(),cfg);path=core.global_window(0.,35.)
        hits,_=candidate_obstacle_hits(path['xy'],path['yaw'],pose,[obstacle],cfg)
        valid,reason=core.validate(path,pose,[obstacle])
        assert bool(hits[0])is not valid
        outputs.append(valid)
    assert outputs==([False,False]if physically_blocked else [False,True])
