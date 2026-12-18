"""Only actual nodes in this workspace block a second launch."""
import importlib.util
from pathlib import Path

_source=Path(__file__).resolve().parents[1]/'tools/navigation_process_guard.py'
_spec=importlib.util.spec_from_file_location('navigation_guard',_source)
guard=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


def test_workspace_nodes_are_detected_but_shell_text_is_not():
    workspace=Path('/test/workspace')
    node=str(workspace/'install/morai_navigation/lib/morai_navigation/path_tracker')
    assert guard.owned_node([node,'--ros-args'],workspace)=='path_tracker'
    assert guard.owned_node(['/usr/bin/python3',node,'--ros-args'],workspace)=='path_tracker'
    assert guard.owned_node(['/bin/bash','-c','echo '+node],workspace) is None
    assert guard.owned_node([node.replace('/test/workspace','/other')],workspace) is None
