"""Read-only map/route audit: python3 -m morai_merge.audit_map --map DIR --route JSON."""
import argparse,json
from pathlib import Path
from .geometry import Line
from .map_sections import MergeMap

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--map',type=Path,required=True);p.add_argument('--route',type=Path,required=True)
    args=p.parse_args();data=json.loads(args.route.read_text())
    route=Line(data['points']);m=MergeMap(json.loads((args.map/'link_set.json').read_text()))
    sections=m.sections(route,data['links'])
    print(json.dumps(dict(sections=[s.report()for s in sections],rejections=m.rejections,
        map_link_count=len(m.lines),route_length_m=route.length,advisory_only=True),indent=2))

if __name__=='__main__':main()
