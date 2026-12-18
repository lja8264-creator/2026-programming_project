import json,threading,time
from morai_navigation.stop_snapshot import StopSnapshots


def payload(value):return dict(captured_at_unix=1.,config={},status={'reason':'CURRENT_BODY_OCCUPIED'},
    feedback=None,messages={'vehicle':{'value':value}})


def test_evidence_rotates_without_unbounded_runtime_data(tmp_path):
    recorder=StopSnapshots(tmp_path,capacity=2,convert=lambda v:v)
    try:
        for i in range(5):
            assert recorder.submit(payload(i));recorder.future.result(timeout=2.)
        files=sorted(tmp_path.glob('*.json'));assert len(files)==2
        assert sorted(json.loads(p.read_text())['sequence']for p in files)==[3,4]
        assert not list(tmp_path.glob('*.tmp'))
    finally:recorder.close()


def test_slow_disk_cannot_block_execution_or_build_a_queue(tmp_path):
    recorder=StopSnapshots(tmp_path,convert=lambda v:v);entered=threading.Event();release=threading.Event()
    original=recorder._write
    def slow(*a):entered.set();release.wait(2.);return original(*a)
    recorder._write=slow
    try:
        assert recorder.submit(payload(1));assert entered.wait(1.)
        started=time.monotonic();assert not recorder.submit(payload(2));assert time.monotonic()-started<.05
    finally:
        release.set();recorder.future.result(timeout=2.);recorder.close()
