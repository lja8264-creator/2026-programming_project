"""Open the 8-environment live_grid viewer for the active parking training controller."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import psutil
from parking_rl.auto_train import atomic_json
from parking_rl.parking_curriculum import STATE, alive

ROOT = Path(__file__).resolve().parents[1]


def main():
    job = json.loads((STATE / "job.json").read_text())
    controller = Path(job["controller"]).resolve()
    view_job = STATE / "viewer_job.json"
    old = json.loads(view_job.read_text()) if view_job.exists() else None
    viewer_module = "parking_rl.live_grid"
    if old and alive(old) and old.get("controller") == str(controller) and old.get("viewer_module") == viewer_module:
        print(f"Viewer already running (PID {old['pid']}) for {controller}", flush=True)
        return
    ready = STATE / "viewer_ready.json"
    ready.unlink(missing_ok=True)
    screenshot = STATE / "viewer.png"
    command = [
        sys.executable,
        "-m",
        viewer_module,
        "--run",
        str(controller),
        "--ready-file",
        str(ready),
        "--screenshot-file",
        str(screenshot),
    ]
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (STATE / "viewer.log").open("w") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    deadline = time.monotonic() + 20
    while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    if process.poll() is not None:
        raise RuntimeError(f"Viewer exited with code {process.returncode}. See {STATE / 'viewer.log'}")
    atomic_json(
        view_job,
        dict(
            pid=process.pid,
            created_at=psutil.Process(process.pid).create_time(),
            controller=str(controller),
            viewer_module=viewer_module,
        ),
    )
    if ready.exists() and old and alive(old):
        try:
            prev = psutil.Process(old["pid"])
            if any(name in prev.cmdline() for name in ("parking_rl.live_view", "parking_rl.live_grid")):
                prev.terminate()
        except Exception:
            pass
    print(f"Opened live_grid viewer (PID {process.pid}) for {controller}", flush=True)
    if ready.exists():
        print(ready.read_text()[:500], flush=True)


if __name__ == "__main__":
    main()
