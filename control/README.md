# 급제동 및 제어 파트

급제동은 차량 명령을 최종 제동 한계로 제한하는 독립 안전 제동으로 구현한다.

- `pid/morai_common/safety.py`: 장애물까지의 정지 거리와 속도 상한을 계산하고 급제동 사유를 판정
- `pid/vehicle_command_bridge.py`: 안전 상한을 차량 명령에 적용하고 급제동 래치를 관리
- `pid/longitudinal_control.py`: 속도 추종 및 종방향 감속 피드포워드 제어
- `tests/test_brake_steering.py`: 제동 중 조향 및 안정성 회귀 검사
- `tests/test_bridge_safety_recovery.py`: 안전 래치와 복구 동작 검사
- `tests/test_collision_batch.py`: 점유 장애물 일괄 충돌 검사

원본 통합 저장소의 현재 구현은
[`lja8264_2026_programing-project`](https://github.com/lja8264-creator/lja8264_2026_programing-project)
를 기준으로 한다.
