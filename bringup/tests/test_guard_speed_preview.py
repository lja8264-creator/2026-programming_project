"""Speed planning regressions; never publish controls or open simulator ports."""
import copy
import json
import math

import numpy as np
import pytest
from morai_common.safety import VehicleEnvelope,braking_envelope
from morai_navigation.guard_speed_preview import GuardPreviewSettings,guard_speed_preview,_forecast

# Responsible measured polygon and path/poses from the real MORAI first-latch
# event at 1793242408.256. Other objects did not cause the first guard collision.
# This frozen regression does not pretend the old occupancy was sensed earlier.
RECORDED = {'pose': [141.91685485839844, 1607.3782958984375, 0.5115849230258152],
 'speed_mps': 2.542350822024875,
 'requested_mps': 2.2111723227717217,
 'sensor_age': 0.3050096035003662,
 'measured_curvature': -0.20695541402566817,
 'braking_result': {'speed_cap_mps': 1.9939405873537372,
                    'safe_speed_limit_mps': 1.9939405873537372,
                    'clearance_m': 3.8000000000000003,
                    'required_stopping_m': 4.781151129455983,
                    'emergency': True,
                    'sensor_age_s': 0.3050096035003662,
                    'reason': 'EMERGENCY_BRAKE'},
 'obstacle': {'id': 0,
              'source_id': 0,
              'center': [146.78881638912674, 1604.2623037193355, 1.0168350060485667],
              'size': [7.0331753431755715, 2.9701697537313976, 2.8439157491018174],
              'yaw': 0.7848750310865257,
              'extra_padding': 0.0,
              'polygon': [[144.2400605634897, 1603.6919605015557],
                          [145.19600202432068, 1600.9146759192745],
                          [145.2188381645673, 1600.8595445997787],
                          [145.223395388172, 1600.8535537563266],
                          [145.2655910733228, 1600.8113580711758],
                          [145.32072239281845, 1600.7885219309292],
                          [145.38039610303233, 1600.7885219309292],
                          [145.43552742252797, 1600.8113580711758],
                          [150.18778436336672, 1605.5585879936716],
                          [150.22998004851752, 1605.6007836788224],
                          [150.2391208037129, 1605.614260800293],
                          [150.26195694395952, 1605.6693921197889],
                          [150.26195694395952, 1605.7290658300026],
                          [150.2391208037129, 1605.7841971494984],
                          [150.1969251185621, 1605.8263928346491],
                          [150.19449118418007, 1605.8287157812788],
                          [150.13935986468442, 1605.8515519215255],
                          [150.07968615447055, 1605.8515519215255],
                          [150.06121021583724, 1605.845730943525],
                          [145.25335358562126, 1604.2221040579782],
                          [144.95151043032357, 1604.1196906456296],
                          [144.5036972451568, 1603.963835463731],
                          [144.4238815351082, 1603.9351431616262],
                          [144.37031850462077, 1603.9132267123828],
                          [144.31518718512513, 1603.890390572136],
                          [144.27299149997432, 1603.8481948869853],
                          [144.25796673147963, 1603.8265449348764],
                          [144.235130591233, 1603.7714136153807],
                          [144.235130591233, 1603.711739905167]],
              'velocity': [0.0, 0.0],
              'velocity_uncertainty': 0.0,
              'turn_rate': 0.0,
              'last_observed': 1793242407.9510949,
              'partial': False,
              'surface_only': False},
 'path': [[141.93434723457386, 1607.4180302601505, 0.4620030225927051],
          [142.1611414012598, 1607.5234736841628, 0.41135891878892844],
          [142.3926764703791, 1607.6179753739627, 0.36668756933674035],
          [142.86605257519062, 1607.7790251431004, 0.29473242121458215],
          [143.34838875113294, 1607.9107630041774, 0.24315451490820741],
          [143.83591062151604, 1608.0217374959047, 0.20807169502061576],
          [144.32638661434174, 1608.1188185394105, 0.18507764242109512],
          [144.81864227824437, 1608.2064267362007, 0.16744297980460085],
          [145.3124197003995, 1608.2849749375205, 0.14599680407576274],
          [145.80807804455284, 1608.3505342292497, 0.11433624625040284],
          [146.30577576586217, 1608.398117143666, 0.07594537134092874],
          [146.80491387105843, 1608.4270527304711, 0.04254963827014766],
          [147.30466954762537, 1608.4423699583774, 0.022193737484518087],
          [147.8045972157711, 1608.4507269206963, 0.013434465987289689],
          [148.3045630166431, 1608.456546564834, 0.010734483677288999],
          [148.80453624361834, 1608.4617207553833, 0.010302411225783325],
          [149.30450872987407, 1608.4669611077522, 0.01079862379685934],
          [149.80447726964752, 1608.472558419954, 0.011599479303418285],
          [150.30444165667222, 1608.4785184823634, 0.012057963630140476],
          [150.80440610640304, 1608.4844877439236, 0.011536898774445515],
          [151.30437666606682, 1608.4899331483207, 0.010098490777061162],
          [151.80435522874868, 1608.494582546054, 0.008644575010302389],
          [152.80432046725443, 1608.5029212907755, 0.008872349273941666],
          [153.8042734929021, 1608.512606323975, 0.009880583169725904],
          [154.8042339334854, 1608.5214626615345, 0.007647141670056142],
          [155.80420767398425, 1608.52870746082, 0.007433037980346575],
          [156.8041790308371, 1608.5362734817538, 0.007011641956016763],
          [157.80416536622232, 1608.5413232409683, 0.002426887556972149],
          [158.8041636710567, 1608.5406253132492, -0.003911089084516311],
          [159.80412854816137, 1608.532604051623, -0.01340764777173618],
          [160.80390842198045, 1608.5119889623875, -0.027794126316170887],
          [161.8033261972578, 1608.4780173451536, -0.04015332748911149],
          [162.80222175475856, 1608.4311673763846, -0.05301670373537932],
          [163.80058892268718, 1608.3740789694357, -0.061049592336480926],
          [164.79827126325654, 1608.3061779355753, -0.07721834257876263],
          [165.79440210089882, 1608.21846820723, -0.09764676590135352],
          [166.7887917301101, 1608.1127712984721, -0.11399421165180534],
          [167.78112794679626, 1607.98932681752, -0.13533439058926883],
          [168.76995114353784, 1607.8404262422887, -0.1639329514643643],
          [169.75432790215208, 1607.664465434219, -0.18868430761986713],
          [170.73422809524166, 1607.4650864168223, -0.2145792337684344],
          [171.70722690996928, 1607.234501504133, -0.25332936413610063],
          [172.66851729046138, 1606.9593420739088, -0.30865729002116454],
          [173.60824560811994, 1606.6181641702626, -0.3933515807954262],
          [174.4089065411931, 1606.2429582544648, -0.4794413916970789],
          [175.14840130387674, 1605.8195116545076, -0.5630395930543051],
          [175.92680617559054, 1605.2795472390474, -0.6357667708096324]],
 'prior_observed_poses': [[139.20301818847656, 1595.8154296875, 1.6267751739600353, 3.1428888108995223],
                          [139.19259643554688,
                           1596.146728515625,
                           1.6241216002498802,
                           3.4127214219835067],
                          [139.18402099609375,
                           1596.4439697265625,
                           1.620655762407251,
                           3.3477192454867892],
                          [139.17398071289062,
                           1596.8509521484375,
                           1.615835174518098,
                           3.2754529847039118],
                          [139.16868591308594,
                           1597.0999755859375,
                           1.6127483044985875,
                           3.2672821150885687],
                          [139.1627960205078, 1597.436767578125, 1.608657955380335, 3.2708239555358887],
                          [139.15780639648438,
                           1597.8116455078125,
                           1.6044887766938163,
                           3.2791132397121854],
                          [139.15443420410156,
                           1598.171630859375,
                           1.6003254569616954,
                           3.3065454165140786],
                          [139.15283203125, 1598.47119140625, 1.5964476280984305, 3.3445959621005588],
                          [139.1524658203125, 1598.813232421875, 1.591553803279301, 3.4280676311916776],
                          [139.15362548828125, 1599.125732421875, 1.5868962008488618, 3.55871491962009],
                          [139.15713500976562, 1599.519287109375, 1.5814878533071286, 3.720031314425998],
                          [139.1613311767578, 1599.83056640625, 1.5781290745403205, 3.8439133432176376],
                          [139.16896057128906, 1600.278076171875, 1.5747750894634749, 3.98148324754503],
                          [139.1764678955078, 1600.657470703125, 1.5722288411452505, 3.9740943908691406],
                          [139.19540405273438, 1601.4443359375, 1.564595688828865, 3.7597049607170954],
                          [139.19540405273438, 1601.4443359375, 1.564595688828865, 3.7597049607170954],
                          [139.22134399414062,
                           1602.1939697265625,
                           1.547093926777082,
                           3.4791093402438693],
                          [139.2387237548828,
                           1602.5386962890625,
                           1.5313647647468565,
                           3.3375329441494412],
                          [139.25137329101562,
                           1602.7359619140625,
                           1.519847924612809,
                           3.2575013902452254],
                          [139.27755737304688,
                           1603.062744140625,
                           1.4963982585824425,
                           3.1129776106940374],
                          [139.3103790283203, 1603.373046875, 1.4683810049664823, 3.0061764187282987],
                          [139.35755920410156, 1603.7119140625, 1.431082368635487, 2.9319964514838324],
                          [139.41773986816406, 1604.042236328125, 1.3878121261922063, 2.845966551038954],
                          [139.47964477539062, 1604.31396484375, 1.347317696553115, 2.7779989772372775],
                          [139.54873657226562, 1604.565673828125, 1.3048000634338912, 2.706385188632541],
                          [139.63548278808594,
                           1604.829833984375,
                           1.2553217261735272,
                           2.6163371404012046],
                          [139.7337188720703,
                           1605.0809326171875,
                           1.2021059086393455,
                           2.5246127446492515],
                          [139.833251953125, 1605.29736328125, 1.150971884129279, 2.431647777557373],
                          [139.95533752441406,
                           1605.5257568359375,
                           1.0918027697153079,
                           2.3273960749308267],
                          [140.01856994628906, 1605.632080078125, 1.063243829133625, 2.316600481669108],
                          [140.19967651367188, 1605.904541015625, 0.9887261849882266, 2.25136227077908],
                          [140.27838134765625, 1606.010986328125, 0.9592159632651674, 2.23450501759847],
                          [140.42831420898438,
                           1606.1976318359375,
                           0.9064454262652477,
                           2.215580145517985],
                          [140.58755493164062,
                           1606.3763427734375,
                           0.8549095307466884,
                           2.2042686409420438],
                          [140.74465942382812,
                           1606.535888671875,
                           0.8072282945899095,
                           2.2002410888671875],
                          [140.90960693359375, 1606.6884765625, 0.7598394735208218, 2.2098422050476074],
                          [141.10226440429688, 1606.849853515625, 0.7073261978822031, 2.24636263317532],
                          [141.25885009765625, 1606.96923828125, 0.6665707784562844, 2.2939276695251465],
                          [141.67221069335938, 1607.241943359375, 0.5662409780775115, 2.46205382876926]]}


def obstacle(x=20.,y=0.,velocity=(0.,0.)):
    return dict(id=7,center=np.array([x,y,1.]),size=np.array([4.,1.8,1.5]),yaw=0.,
        polygon=np.array([[x-2,y-.9],[x+2,y-.9],[x+2,y+.9],[x-2,y+.9]]),
        velocity=np.asarray(velocity),extra_padding=0.)


def straight():
    xy=np.column_stack([np.arange(0.,35.1,.25),np.zeros(141)])
    return xy,np.zeros(len(xy))


def recorded():
    e=copy.deepcopy(RECORDED)
    for key in ('center','size','polygon','velocity'):e['obstacle'][key]=np.asarray(e['obstacle'][key])
    path=np.asarray(e['path'])
    return e,path[:,:2],path[:,2]


def test_recorded_measured_motion_emergency_replays_and_preview_reduces_target():
    e,xy,yaw=recorded();env=VehicleEnvelope();objects=[e['obstacle']]
    actual=braking_envelope(e['pose']+[e['speed_mps']],objects,env,e['requested_mps'],
        e['measured_curvature'],e['sensor_age'])
    assert actual==e['braking_result']
    report=guard_speed_preview(xy,yaw,e['pose']+[e['speed_mps']],objects,env,e['requested_mps'],e['sensor_age'])
    assert 0<report['speed_limit_mps']<e['requested_mps']
    assert report['live_guardian_required'] and report['approximate_sampling']
    assert 1<=len(report['samples'])<=6
    json.dumps(report,allow_nan=False)
    # Counterfactual after deceleration, not an assertion that a new target
    # instantly changes the unsafe measured velocity of the recorded event.
    lowered=report['speed_limit_mps']
    after=braking_envelope(e['pose']+[lowered],objects,env,lowered,e['measured_curvature'],e['sensor_age'])
    assert not after['emergency']


def test_recorded_prior_pose_sees_the_constraint_before_the_latch_position():
    e,xy,yaw=recorded();history=np.asarray(e['prior_observed_poses'])
    keep=np.r_[True,np.linalg.norm(np.diff(history[:,:2],axis=0),axis=1)>1e-6];history=history[keep]
    route=np.vstack([history[:,:2],xy]);heading=np.r_[history[:,2],yaw]
    # At this earlier observed pose the original live guard still reported
    # clear; frozen later occupancy is used only as a static replay scenario.
    pose=history[np.argmin(abs(history[:,1]-1604.314))]
    report=guard_speed_preview(route,heading,pose,[e['obstacle']],VehicleEnvelope(),e['requested_mps'],e['sensor_age'])
    assert np.linalg.norm(pose[:2]-e['pose'][:2])>3.
    assert 0<report['speed_limit_mps']<e['requested_mps']
    assert any(s['station_m']>0 and s['guard_limit_mps'] is not None for s in report['samples'])


def test_reaction_delayed_deceleration_can_reach_future_cap(monkeypatch):
    import morai_navigation.guard_speed_preview as module
    def controlled_guard(pose,objects,envelope,requested,*args):
        limit=2. if pose[0]>=10. else float('inf')
        return dict(safe_speed_limit_mps=limit,clearance_m=None,emergency=False)
    monkeypatch.setattr(module,'braking_envelope',controlled_guard)
    xy,yaw=straight();settings=GuardPreviewSettings();age=.3
    report=guard_speed_preview(xy,yaw,[0.,0.,0.,8.],[obstacle(y=30.)],VehicleEnvelope(),8.,age,settings)
    limit=report['speed_limit_mps'];delay=settings.reaction_s+age
    constrained=[s for s in report['samples'] if s['guard_limit_mps'] is not None]
    first=constrained[0];station=first['station_m'];future=first['guard_limit_mps']
    # Travel at the entry limit throughout reaction delay, then brake at the
    # same configured deceleration. No instantaneous response is assumed.
    travel=limit*delay+max(0.,limit*limit-future*future)/(2*settings.deceleration_mps2)
    assert travel<=station+1e-9
    old_front_only=math.sqrt(future*future+2*settings.deceleration_mps2*(station-3.5))
    old_travel=old_front_only*delay+(old_front_only*old_front_only-future*future)/(2*settings.deceleration_mps2)
    assert old_travel>station
    assert report['deceleration_delay_reserve_m']>=8.*delay
    assert 0<limit<8.


def test_empty_and_side_objects_do_not_request_a_bogus_stop():
    xy,yaw=straight();env=VehicleEnvelope()
    for objects in ([],[obstacle(y=20.)]):
        report=guard_speed_preview(xy,yaw,[0.,0.,0.,0.],objects,env,30/3.6,.2)
        assert report['speed_limit_mps']==30/3.6
        json.dumps(report,allow_nan=False)
        if objects:assert any(s['arrival_s']>0 for s in report['samples'])


def test_new_close_wall_caps_zero_and_farther_wall_cannot_tighten_limit():
    xy,yaw=straight();env=VehicleEnvelope()
    caps=[]
    for x in (3.,12.,20.,30.):
        report=guard_speed_preview(xy,yaw,[0.,0.,0.,4.],[obstacle(x=x)],env,30/3.6,.2)
        caps.append(report['speed_limit_mps'])
    assert caps[0]==0.
    assert np.all(np.diff(caps)>=-1e-9)


def test_forecast_preserves_current_occupancy_and_grows_future_uncertainty_without_mutation():
    obj=obstacle(velocity=(4.,-1.));obj.update(velocity_uncertainty=.2,turn_rate=.1)
    original=copy.deepcopy(obj);forecast=_forecast([obj],2.)
    assert len(forecast)==2 and forecast[0] is obj
    predicted=forecast[1]
    assert np.allclose(predicted['center'][:2],obj['center'][:2]+[8.,-2.])
    assert np.allclose(predicted['polygon'],obj['polygon']+[8.,-2.])
    assert predicted['extra_padding']>=.4
    for key in ('center','polygon','velocity'):assert np.array_equal(obj[key],original[key])


@pytest.mark.parametrize('fault',['xy_nan','yaw_nan','pose_nan','repeated_point','negative_age','nan_requested','too_many_samples'])
def test_invalid_geometry_or_timing_is_rejected_even_when_no_objects(fault):
    xy,yaw=straight();pose=np.array([0.,0.,0.,0.]);age=.2;requested=8.;settings=GuardPreviewSettings()
    if fault=='xy_nan':xy[1,0]=float('nan')
    if fault=='yaw_nan':yaw[1]=float('nan')
    if fault=='pose_nan':pose[0]=float('nan')
    if fault=='repeated_point':xy[1]=xy[0]
    if fault=='negative_age':age=-1.
    if fault=='nan_requested':requested=float('nan')
    if fault=='too_many_samples':settings=GuardPreviewSettings(max_samples=7)
    with pytest.raises(ValueError):guard_speed_preview(xy,yaw,pose,[],VehicleEnvelope(),requested,age,settings)


# Second real latch at175.209,1605.710: nominal path curvature cleared the
# forecast while measured curvature still pointed into source object2.
RECORDED_BIAS = {'pose': [175.2091522216797, 1605.7100830078125, -0.5235730095147524],
 'speed_mps': 3.3560707834031844,
 'requested_mps': 2.7777777777777777,
 'sensor_age': 0.15088462829589844,
 'measured_curvature': -0.11744200959861106,
 'braking_result': {'speed_cap_mps': 2.604273123005603,
                    'safe_speed_limit_mps': 2.604273123005603,
                    'clearance_m': 4.5,
                    'required_stopping_m': 5.996807042682745,
                    'emergency': True,
                    'sensor_age_s': 0.15088462829589844,
                    'reason': 'EMERGENCY_BRAKE'},
 'obstacle': {'id': 2,
              'source_id': 2,
              'center': [176.6924428634241, 1599.95466559509, 0.631835387937145],
              'size': [2.712850604931191, 1.0126751732905177, 1.612057722581703],
              'yaw': 0.31186932171634607,
              'extra_padding': 0.0,
              'polygon': [[175.38278022768498, 1599.793411064669],
                          [175.38278022768498, 1599.5963706254408],
                          [175.4581843392835, 1599.4143289965612],
                          [175.458928655535, 1599.4126992357212],
                          [175.46079513058706, 1599.4102787030745],
                          [175.60012376133315, 1599.2709500723283],
                          [175.78216539021298, 1599.1955459607298],
                          [175.979205829441, 1599.1955459607298],
                          [176.0487310464583, 1599.2151390165302],
                          [177.46080918691726, 1599.670414219918],
                          [177.60565279969893, 1599.7181479817596],
                          [177.78769442857876, 1599.7935520933581],
                          [177.92702305932485, 1599.9328807241043],
                          [178.00242717092337, 1600.114922352984],
                          [178.00242717092337, 1600.3119627922122],
                          [177.92702305932485, 1600.4940044210919],
                          [177.9265150396087, 1600.495143604537],
                          [177.7871864088626, 1600.634472235283],
                          [177.78661782138158, 1600.634933498325],
                          [177.60457619250175, 1600.7103376099235],
                          [177.40753575327372, 1600.7103376099235],
                          [177.37121772783394, 1600.7008913900286],
                          [176.15920704786708, 1600.3147561738801],
                          [175.7795545989094, 1600.1901854358935],
                          [175.59751297002958, 1600.1147813242949],
                          [175.4581843392835, 1599.9754526935487]],
              'velocity': [0.0, 0.0],
              'velocity_uncertainty': 0.0,
              'turn_rate': 0.0,
              'last_observed': 1793242883.4006324,
              'partial': False,
              'surface_only': False},
 'path': [[175.16452576493253, 1605.6825430309145, -0.5375293743492401],
          [175.37599872983887, 1605.5536615382084, -0.5628865395432301],
          [175.5834828914656, 1605.4181903112446, -0.585226864766769],
          [175.7893555354929, 1605.2797445904664, -0.6053017442876506],
          [175.99169034410468, 1605.1357318156365, -0.629784660375775],
          [176.190928568984, 1604.9870842012854, -0.6475484127643301],
          [176.38848713564497, 1604.835617259883, -0.6697247937565562],
          [176.58135999205055, 1604.6779381297222, -0.6924229823853717],
          [176.77218802388944, 1604.5173689346375, -0.7078394961032094],
          [176.96054692399937, 1604.3534379310393, -0.7295155247785302],
          [177.14457030394667, 1604.184442260123, -0.7487599718506237],
          [177.32680303043674, 1604.0130823878746, -0.7656424238619142],
          [177.5053797088716, 1603.8376145683835, -0.7865233738986948],
          [177.68057205127795, 1603.65851634064, -0.8023528354229851],
          [177.85384442772525, 1603.4771286724795, -0.822004847633845],
          [178.02215185424558, 1603.2909660340474, -0.8428281656042313],
          [178.18795699724038, 1603.102254149032, -0.857840449616014],
          [178.3509313437875, 1602.910734098941, -0.8789102478318173],
          [178.50887500728126, 1602.7149114762055, -0.8982722226877844],
          [178.66453781303755, 1602.5169395712787, -0.9153744548836777],
          [178.8159492964119, 1602.3154886905813, -0.9364505686141307],
          [178.96329431665654, 1602.110905620088, -0.9528779409156993],
          [179.1082075563264, 1601.9043039217763, -0.9723173064536301],
          [179.2476269814507, 1601.6939382451333, -0.9925890686194645],
          [179.38413636906168, 1601.481495264271, -1.007225596807531],
          [179.51750595174934, 1601.2668706203497, -1.0271132979920923],
          [179.64559935947824, 1601.0489297334748, -1.0457280018079478],
          [179.77105913222846, 1600.8291902820667, -1.0626422173602217],
          [179.89194661294655, 1600.6066051790974, -1.0843056436777085],
          [180.00799607134851, 1600.3812002147752, -1.1023418410117016],
          [180.1209973297697, 1600.1539564592647, -1.1242783418888482],
          [180.22721084513734, 1599.9233273175487, -1.1477465912053717],
          [180.32948740163383, 1599.690887508963, -1.1650466083387998],
          [180.4276986635725, 1599.4566286699167, -1.187459864833577],
          [180.51939318492583, 1599.2199921947781, -1.2075564645778218],
          [180.60802862933562, 1598.9822087960679, -1.2241498945359977],
          [180.69177232712724, 1598.7427952601556, -1.2438140335992895],
          [180.7709285382541, 1598.5018999469662, -1.2592313721573796],
          [180.8472398188676, 1598.26005777804, -1.2768452993115968],
          [180.9178783208192, 1598.0164697942391, -1.2955830028760795],
          [180.98509791719707, 1597.7718552918875, -1.3096199287616752],
          [181.04890809998142, 1597.5262385686906, -1.3285471934134219],
          [181.10684793000024, 1597.2791434193605, -1.346207216061352],
          [181.16194823063654, 1597.0314099600146, -1.3611808940629997],
          [181.21245308760194, 1596.7827396422313, -1.3792302598901054],
          [181.2585411163162, 1596.5333655411177, -1.3931541178473377]]}


def test_second_recorded_latch_nominal_miss_is_found_by_observed_curvature_bias():
    e=copy.deepcopy(RECORDED_BIAS);objects=[e['obstacle']]
    for key in ('center','size','polygon','velocity'):objects[0][key]=np.asarray(objects[0][key])
    path=np.asarray(e['path']);pose=e['pose']+[e['speed_mps']];env=VehicleEnvelope()
    actual=braking_envelope(pose,objects,env,e['requested_mps'],e['measured_curvature'],e['sensor_age'])
    assert actual==e['braking_result']
    nominal=guard_speed_preview(path[:,:2],path[:,2],pose,objects,env,e['requested_mps'],e['sensor_age'])
    biased=guard_speed_preview(path[:,:2],path[:,2],pose,objects,env,e['requested_mps'],e['sensor_age'],
        measured_curvature=e['measured_curvature'])
    assert nominal['reason']=='GUARD_PREVIEW_CLEAR'
    assert 0<biased['speed_limit_mps']<nominal['speed_limit_mps']
    first=biased['samples'][0]
    assert first['bias_adjusted_curvature']==pytest.approx(e['measured_curvature'])
    assert first['biased_guard_limit_mps']==pytest.approx(actual['safe_speed_limit_mps'])
    assert 1<=len(biased['samples'])<=6 and len(biased['samples'])<=biased['evaluated_arcs']<=12
    assert all(abs(s['bias_adjusted_curvature'])<=env.route_curvature_limit for s in biased['samples'])
    json.dumps(biased,allow_nan=False)


def test_measured_bias_can_only_tighten_nominal_and_identical_curvature_does_not_duplicate_work():
    e,xy,yaw=recorded();pose=e['pose']+[e['speed_mps']];objects=[e['obstacle']];env=VehicleEnvelope()
    nominal=guard_speed_preview(xy,yaw,pose,objects,env,e['requested_mps'],e['sensor_age'])
    same=guard_speed_preview(xy,yaw,pose,objects,env,e['requested_mps'],e['sensor_age'],
        measured_curvature=nominal['nominal_curvature_at_vehicle'])
    assert same['speed_limit_mps']==nominal['speed_limit_mps']
    assert same['curvature_bias']==0. and same['evaluated_arcs']==len(same['samples'])
    for measured in (0.,.1,-.3,1.):
        biased=guard_speed_preview(xy,yaw,pose,objects,env,e['requested_mps'],e['sensor_age'],measured_curvature=measured)
        assert biased['speed_limit_mps']<=nominal['speed_limit_mps']
        assert all(abs(s['bias_adjusted_curvature'])<=env.route_curvature_limit for s in biased['samples'])


@pytest.mark.parametrize('measured',[float('nan'),float('inf'),-float('inf')])
def test_nonfinite_measured_curvature_is_rejected_even_with_empty_occupancy(measured):
    xy,yaw=straight()
    with pytest.raises(ValueError):guard_speed_preview(xy,yaw,[0.,0.,0.,0.],[],VehicleEnvelope(),8.,.2,measured_curvature=measured)

