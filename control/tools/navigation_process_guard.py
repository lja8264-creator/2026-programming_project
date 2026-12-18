#!/usr/bin/env python3
"""Reject a second command/planning stack, including nodes outside launch locks."""
from pathlib import Path
import sys


def owned_node(argv, workspace):
    executables = {
        'morai_navigation': ('path_tracker', 'local_path_executor', 'lattice_route_planner'),
        'morai_merge': ('merge_path_executor', 'merge_coordinator'),
    }
    allowed = {str(workspace / 'install' / package / 'lib' / package / name)
               for package, names in executables.items() for name in names}
    # Python entry points have an interpreter before their executable. Do not
    # match shell commands or arbitrary argument text mentioning a node name.
    for arg in argv[:2]:
        if arg in allowed:
            return Path(arg).name
    return None


def main():
    workspace = Path(__file__).resolve().parent.parent
    found = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        except (OSError, UnicodeError):
            continue
        name = owned_node(argv, workspace)
        if name:
            found.append((entry.name, name))
    if found:
        print('기존 독립 주행 노드가 남아 있어 중복 실행을 막았습니다: ' +
              ', '.join(f'{name} PID {pid}' for pid, name in found), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
