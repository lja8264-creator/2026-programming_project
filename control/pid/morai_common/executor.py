"""Single-threaded executor selection; callbacks and their order of data are unchanged.

rclpy's default SingleThreadedExecutor rebuilds its wait set in Python on every
wake-up, which costs most of a busy node's CPU. The C++ EventsExecutor dispatches
the same callbacks with far less overhead. Set MORAI_EXECUTOR=single to use the
stock executor again without rebuilding.
"""
import os
from rclpy.executors import SingleThreadedExecutor


def make_single_executor():
    if os.environ.get('MORAI_EXECUTOR', 'events').strip().lower() != 'single':
        try:
            from rclpy.experimental import EventsExecutor
            return EventsExecutor()
        except (ImportError, AttributeError):
            pass
    return SingleThreadedExecutor()


def spin(node):
    """Drop-in for rclpy.spin(node)."""
    # EventsExecutor cannot wait on guard conditions; such nodes keep the
    # stock executor.
    executor = SingleThreadedExecutor() if list(node.guards) else make_single_executor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        try:
            executor.remove_node(node)
            executor.shutdown()
        except Exception:
            pass
