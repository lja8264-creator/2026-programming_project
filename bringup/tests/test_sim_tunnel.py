import json
from pathlib import Path
from morai_common.sim_tunnel import skip_sim_objects
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from test_local_path_executor import executor
from test_bridge_safety_recovery import bridge, wall


def test_recorded_poses(monkeypatch):
    state = CmdAndPoseVel()
    state.status = state.VALID
    state.header.frame_id = 'mgeo_local'
    p = state.pose.position
    p.x, p.y = 107., 990.
    monkeypatch.delenv('MORAI_SIM_TUNNEL_ZONE', raising=False)
    assert not skip_sim_objects(state)
    monkeypatch.setenv('MORAI_SIM_TUNNEL_ZONE', str(Path(__file__).resolve().parents[1] /
        'src/morai_bringup/config/gnss_denied_zones.json'))
    for x, y, inside in [(180.,1030.,False),(157.,1017.,True),(107.,990.,True),
                         (62.,966.,True),(56.,963.,False),(6.,968.,False)]:
        p.x, p.y = x, y
        assert skip_sim_objects(state) == inside


def synthetic_zone(monkeypatch, tmp_path):
    zone = tmp_path / 'zone.json'
    zone.write_text(json.dumps(dict(name='katri_tunnel_1',frame='mgeo_local',
                                    polygon=[[-1,-1],[1,-1],[1,1],[-1,1]])))
    monkeypatch.setenv('MORAI_SIM_TUNNEL_ZONE', str(zone))


def test_executor_rechecks_same_wall_on_exit(executor, monkeypatch, tmp_path):
    synthetic_zone(monkeypatch, tmp_path)
    n = executor
    wall(n.objects, 10., 0.)
    n.tick()
    assert n.output.msg.valid and len(n.objects.objects) == 1
    n.state.pose.position.x = 1.1
    n.tick()
    assert n.output.msg.blocked and 'FULL_BODY_COLLISION' in n.output.msg.status


def test_bridge_rechecks_on_exit(bridge, monkeypatch, tmp_path):
    synthetic_zone(monkeypatch, tmp_path)
    n = bridge
    n.safety_latched = False
    n.command.active, n.command.stop = True, False
    wall(n.tracked, 4., 0.)
    assert n.safety(n.command)['reason'] == 'TUNNEL_LANE_SPEED_OVERRIDE'
    n.state.pose.position.x = 1.1
    assert n.safety(n.command)['emergency']
