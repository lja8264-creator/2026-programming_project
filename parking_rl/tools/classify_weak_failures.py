#!/usr/bin/env python3
"""Classify failures from diagnose_weak_cells.py output.

Classes
  EARLY_CONTACT : collision/intrusion/out-of-drivable within the first 6 s (wrong first commitment or infeasible start)
  LATE_CONTACT  : collision/intrusion later in the manoeuvre
  HESITATION    : timeout with many gear shifts and little progress in the last 30 % of the episode
  SLOW_PROGRESS : timeout while still making steady progress (ran out of time)
  STUCK_FAR     : timeout, never got within 1.5 m of the goal
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

CONTACT = {"obstacle_collision", "other_bay_intrusion", "out_of_drivable", "forbidden_zone_intrusion"}


def classify(ep: dict) -> str:
    tr = ep["trace"]
    if ep["is_success"]:
        return "SUCCESS"
    if ep["outcome"] in CONTACT:
        return "EARLY_CONTACT" if ep["steps"] <= 60 else "LATE_CONTACT"
    if ep["outcome"] != "timeout":
        return "OTHER:" + ep["outcome"]
    pos = [r[5] for r in tr]
    if min(pos) > 1.5:
        return "STUCK_FAR"
    k = int(len(tr) * 0.7)
    tail = tr[k:]
    shifts = sum(1 for a, b in zip(tail, tail[1:]) if a[4] != b[4])
    gain = tail[0][5] - min(r[5] for r in tail)
    return "HESITATION" if (shifts >= 4 and gain < 0.3) else "SLOW_PROGRESS"


def main(path: str) -> None:
    eps = json.load(open(path))["episodes"]
    for split in ("weakset", None):
        rows = [e for e in eps if (e["split"] == "weakset") == (split == "weakset")]
        name = "WEAKSET (new eval-only)" if split else "BENCHMARK L3/L4 (val+test+ood)"
        fails = [e for e in rows if not e["is_success"]]
        print(f"== {name}: success {len(rows) - len(fails)}/{len(rows)}")
        print("   failure classes:", dict(Counter(classify(e) for e in fails)))
        cells = defaultdict(list)
        for e in rows:
            cells[(e["target_bay_id"], e["bucket_tag"][:2])].append(e)
        weak = sorted(((k, v) for k, v in cells.items() if any(not e["is_success"] for e in v)),
                      key=lambda kv: sum(e["is_success"] for e in kv[1]) / len(kv[1]))
        for (bid, t), v in weak[:12]:
            c = Counter(classify(e) for e in v if not e["is_success"])
            print(f"   {bid} {t}: {sum(e['is_success'] for e in v)}/{len(v)}  {dict(c)}")
        if split:
            by_mode = defaultdict(list)
            for e in rows:
                by_mode[e.get("scene_mode")].append(e["is_success"])
            print("   by scene:", {m: f"{sum(v)}/{len(v)}" for m, v in by_mode.items()})
        early = [e for e in fails if classify(e) == "EARLY_CONTACT"]
        if early:
            first_gear = Counter(e["trace"][0][4] for e in early)
            print(f"   EARLY_CONTACT: median steps {sorted(e['steps'] for e in early)[len(early) // 2]}, "
                  f"first gear {dict(first_gear)}, outcomes {dict(Counter(e['outcome'] for e in early))}")


if __name__ == "__main__":
    main(sys.argv[1])
