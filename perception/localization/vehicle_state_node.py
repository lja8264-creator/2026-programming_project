"""Compatibility entry point for the MORAI vehicle-state publisher.

The implementation lives in vehicle_state_publisher.py in this package.
"""

from .vehicle_state_publisher import (
    VehicleStatePublisher, main, parse_status, transform_state,
)

VehicleStateNode = VehicleStatePublisher

__all__ = ['VehicleStateNode', 'main', 'parse_status', 'transform_state']


if __name__ == '__main__':
    main()
    