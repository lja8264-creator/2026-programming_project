"""Worst-valid-age planning does not change the actual sensor timestamp or TTL."""
import pytest
import rclpy
from morai_common.occupancy import stamp_seconds
from morai_navigation.lattice_route_planner import LatticeRoutePlanner
import morai_navigation.lattice_route_planner as module
from test_preview_latest_inputs import node


def test_configured_delay_budget_is_modeled_without_retiming_observations(monkeypatch,node):
    n,state,objects,_=node;n.guard_preview_sensor_age_reserve=.5
    original_stamp=stamp_seconds(objects.header.stamp);seen=[]
    def cap(*args,**kwargs):
        seen.append(args[6]);return dict(speed_limit_mps=3.,samples=[])
    monkeypatch.setattr(module,'guard_speed_preview',cap);n.tick()
    assert n.output.message.valid and n.output.message.target_speed_mps==3.
    assert seen==[.5]
    report=n.last_report['guard_speed_preview']
    assert report['input_sensor_age_s']<.5==report['modeled_sensor_age_s']
    assert report['input_obstacle_stamp_s']==report['revalidated_obstacle_stamp_s']==original_stamp
    assert stamp_seconds(n.output.message.obstacle_stamp)==original_stamp
    assert n.obstacle_timeout==.5


@pytest.mark.parametrize('reserve',[-.1,.6,float('nan'),float('inf')])
def test_reserve_outside_freshness_contract_is_rejected(reserve):
    rclpy.init(args=['--ros-args','-p',f'guard_preview_sensor_age_reserve_s:={reserve}'])
    try:
        with pytest.raises(ValueError,match='reserve'):
            LatticeRoutePlanner()
    finally:rclpy.shutdown()
