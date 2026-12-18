"""Read-only audit compares marker geometry with decision rather than guessing colors."""
import importlib.util
from pathlib import Path
import numpy as np
spec=importlib.util.spec_from_file_location('audit',Path(__file__).parents[1]/'tools/audit_lattice_replay.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

def marker(index,color,namespace='lattice_candidates',action=0):
    return dict(id=index,ns=namespace,action=action,color=dict(zip(('r','g','b'),color)))

def test_marker_audit_excludes_labels_and_deleteall():
    markers=dict(markers=[marker(0,(.95,.08,.08)),marker(1,(1,.9,0)),marker(2,(.08,.4,1)),
                          marker(99,(.95,.08,.08),'lattice_candidate_labels'),marker(33,(1,0,0),action=3)])
    decision=dict(candidates=[dict(index=i,state=s) for i,s in enumerate(('RED','YELLOW','BLUE'))])
    assert audit.marker_audit(decision,markers)['matches']
    markers['markers'][0]['color']=dict(r=1.,g=.9,b=0.)
    assert audit.marker_audit(decision,markers)['mismatches']==[0]

def test_missing_and_extra_candidate_are_reported():
    result=audit.marker_audit(dict(candidates=[dict(index=3,state='YELLOW')]),dict(markers=[marker(4,(1,.9,0))]))
    assert not result['matches'] and result['mismatches']==[3,4]

def test_serialization_preserves_geometry_and_handles_missing_finite_ranking():
    assert audit.plain(dict(x=np.array([1.,2.]),rank=float('inf'),v=np.float64(3)))==dict(x=[1.,2.],rank=None,v=3.)


def test_ros_parameter_arrays_are_json_serializable():
    from array import array
    import json
    value=dict(parameters={'near_samples':array('d',[.5,3.])},matrix=np.array([np.inf,np.nan]))
    assert json.loads(json.dumps(audit.plain(value),allow_nan=False))==dict(parameters={'near_samples':[.5,3.]},matrix=[None,None])


def test_execution_failure_does_not_leave_the_advisory_blue_choice_visible():
    result=dict(paths=[dict(state='BLUE',obstacle_blocked=False),dict(state='RED',obstacle_blocked=True)],selected_index=0,safe_path_exists=True)
    audit.apply_execution_result(result,dict(path=None))
    assert result['selected_index'] is None and not result['safe_path_exists']
    assert [p['state'] for p in result['paths']]==['YELLOW','RED']
    assert result['status']=='EXECUTION_BLOCKED'


def test_all_obstructed_stays_red_but_no_objects_is_not_an_execution_override():
    result=dict(paths=[dict(state='RED',obstacle_blocked=True)],selected_index=None,safe_path_exists=False)
    audit.apply_execution_result(result,dict(path=None));assert result['status']=='NO_SAFE_PATH'
    result=dict(paths=[dict(state='YELLOW',obstacle_blocked=False)],selected_index=0,safe_path_exists=True)
    audit.apply_execution_result(result,dict(path=None))
    assert result['status']=='EXECUTION_BLOCKED' and result['selected_index'] is None


def test_sampled_gap_is_actual_polygon_distance_and_not_a_collision_gate():
    from types import SimpleNamespace
    cfg=SimpleNamespace(front=2.,rear=1.,half_width=1.)
    xy=np.array([[0.,0.],[1.,0.]]);yaw=np.zeros(2)
    poly=np.array([[4.,-.5],[5.,-.5],[5.,.5],[4.,.5]])
    assert audit.sampled_body_polygon_gap(xy,yaw,poly,cfg)==1.
    poly[:,0]-=2.
    assert audit.sampled_body_polygon_gap(xy,yaw,poly,cfg)==0.
