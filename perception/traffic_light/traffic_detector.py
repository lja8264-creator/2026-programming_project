"""Compatibility import; use morai_traffic_light and run_traffic_camera.sh."""
from morai_traffic_light.detector_node import TrafficLightDetectorNode, main
TrafficDetectorNode = TrafficLightDetectorNode

if __name__ == '__main__':
    main()
