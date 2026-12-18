"""Configured signal slowdown starts later without dropping the stop obligation."""
from pathlib import Path
import yaml
from morai_navigation.traffic_light_fsm import TrafficFsmSettings,TrafficLightFSM

def test_sixty_signal_braking_is_continuous_and_retains_red_and_unknown_stop():
    p=yaml.safe_load((Path(__file__).resolve().parents[1]/'src/morai_bringup/config/lattice_follow.yaml').read_text())['traffic_light_fsm']['ros__parameters']
    cfg=TrafficFsmSettings(**p)
    assert cfg.deceleration_mps2<=2.
    for color in ['STOP','UNKNOWN']:
        f=TrafficLightFSM(cfg);f.set_target('ours');f.observe(color,0.,0.)
        assert f.update(130.,60/3.6,0.,60/3.6)['speed_limit_mps']==60/3.6
        assert f.update(100.,60/3.6,0.,60/3.6)['speed_limit_mps']==60/3.6
        assert 0<f.update(90.,60/3.6,0.,60/3.6)['speed_limit_mps']<60/3.6
        assert f.update(cfg.front_m+cfg.stop_margin_m,0.,0.,60/3.6)['stop']

def test_delayed_pid_from_sixty_stops_with_front_before_line():
    from morai_vehicle_interface.longitudinal_control import SpeedPID
    p=yaml.safe_load((Path(__file__).resolve().parents[1]/'src/morai_bringup/config/lattice_follow.yaml').read_text())['traffic_light_fsm']['ros__parameters']
    f=TrafficLightFSM(TrafficFsmSettings(**p));f.set_target('ours')
    pid=SpeedPID(max_accel=2.,max_decel=2.,deceleration_feedforward=True)
    x=0.;speed=60/3.6;applied=0.;dt=.05;line=160.
    for i in range(1000):
        now=i*dt;f.observe('STOP',now,now)
        result=f.update(line-x,speed,now,60/3.6)
        command=pid.update(result['speed_limit_mps'],speed,1000.+now)
        applied+=(command-applied)*dt/.15
        speed=max(0.,speed+applied*dt);x+=speed*dt
        assert x+f.cfg.front_m<line
        if result['stop'] and speed<.1:break
    else:raise AssertionError('Did not finish the stop')
    assert 0<line-(x+f.cfg.front_m)<2.
