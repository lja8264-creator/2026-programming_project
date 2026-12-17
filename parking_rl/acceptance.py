import json
from pathlib import Path
import yaml


def assess(report_path, criteria_path, output):
    data=json.loads(Path(report_path).read_text());criteria=yaml.safe_load(Path(criteria_path).read_text())
    reasons=[]
    for source in criteria['sources']:
        for stage in criteria['stages']:
            row=data.get(source,{}).get('stages',{}).get(str(stage),{})
            label=f'{source}/stage{stage}'
            if row.get('attempts',0)<criteria['minimum_attempts_per_stage']:reasons.append(label+': insufficient trials')
            if row.get('success_rate',0)<criteria['minimum_success_rate']:reasons.append(label+': success rate below threshold')
            if row.get('collision_rate',1)>criteria['maximum_collision_rate']:reasons.append(label+': collision rate above threshold')
            if row.get('timeout_rate',1)>criteria['maximum_timeout_rate']:reasons.append(label+': timeout rate above threshold')
    result=dict(passed=not reasons,reasons=reasons,criteria=criteria,report=str(report_path),
                scope='2D only; no MORAI qualification implied')
    Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(result,indent=2)+'\n')
    return result
