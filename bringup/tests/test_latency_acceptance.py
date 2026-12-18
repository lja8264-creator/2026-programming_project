import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import pytest
spec=importlib.util.spec_from_file_location('evaluate_input_latency',Path(__file__).parents[1]/'tools/evaluate_input_latency.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def row(i,age=.12,valid=True):
    return dict(kind='receive',elapsed_s=i+.1,topic='current',stamp_ns=(i+1)*10**9,stamp_age_s=age,
        receive_monotonic_s=10.+i*.1,valid=valid,status='OK' if valid else 'INVALID')


def test_invalid_heartbeats_cannot_pass_a_slow_or_missing_valid_input():
    rows=[row(i,.001,False)for i in range(30)]+[row(i,.3,True)for i in range(30)]
    result=module.evaluate(rows,warmup_s=0.)
    assert not result['delivery_target_passed']
    assert result['topics']['current']['age']['median_s']==.3
    assert sum(result['invalid_messages'].values())==30


def test_repeated_same_scan_cannot_manufacture_sample_count():
    result=module.evaluate([row(1)for _ in range(100)],warmup_s=0.)
    assert result['topics']['current']['age']['count']==1 and not result['delivery_target_passed']


def test_good_arrivals_pass_delivery_but_do_not_claim_driving_verification():
    result=module.evaluate([row(i)for i in range(30)],warmup_s=0.)
    assert result['delivery_target_passed'] and result['motion_scope']=='no active motion verified'


def test_future_source_stamp_is_an_error_not_a_latency_improvement():
    result=module.evaluate([row(i)for i in range(30)]+[row(50,-.1)],warmup_s=0.)
    assert not result['delivery_target_passed'] and result['invalid_or_future_stamp']['current']==1


def test_healthy_burst_followed_by_missing_stream_cannot_pass():
    rows=[row(i)for i in range(30)]+[dict(kind='snapshot',elapsed_s=50.)]
    result=module.evaluate(rows,warmup_s=0.)
    assert not result['delivery_target_passed'] and result['final_current_silence_s']>10.


def test_long_gap_is_not_hidden_by_low_percentile_age():
    rows=[row(i)for i in range(30)];rows[-1]['receive_monotonic_s']+=1.
    assert not module.evaluate(rows,warmup_s=0.)['delivery_target_passed']


@pytest.mark.parametrize('age,expected_code',[(.12,0),(.3,1)])
def test_cli_failure_is_visible_to_automated_callers_and_keeps_report(tmp_path,age,expected_code):
    recording=tmp_path/'recording.jsonl';report=tmp_path/'result.json'
    recording.write_text(''.join(json.dumps(row(i,age))+'\n' for i in range(30)))
    result=subprocess.run([sys.executable,str(Path(module.__file__)),str(recording),
        '--output',str(report),'--warmup-s','0'],capture_output=True,text=True,timeout=15)
    assert result.returncode==expected_code,result.stderr
    assert json.loads(report.read_text())['delivery_target_passed']==(expected_code==0)
