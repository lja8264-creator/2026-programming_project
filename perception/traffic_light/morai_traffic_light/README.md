# morai_traffic_light

MORAI 카메라 영상의 6종 신호등 검출 전용 ROS 2 Jazzy 패키지.

- traffic_light_detector: 추론, JSON 검출 결과, 오버레이·상태 토픽.
- traffic_light_viewer: 추론과 독립된 OpenCV 창.
- model.py / overlay.py: ROS와 독립된 모델·표시 함수.

작업 공간에서 `./run_traffic_camera.sh`로 카메라 수신과 함께 실행한다. 전체 인터페이스·학습 모델·검증 범위는 ../../docs/TRAFFIC_6CLASS_CAMERA.md를 확인한다.
