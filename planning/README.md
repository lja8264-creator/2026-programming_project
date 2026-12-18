# 판단 및 경로 계획 파트

이 디렉터리는 이도겸 담당 판단 파트의 구현과 검증 기준을 정리한다.

- `global_path/`: MGeo 기반 전역 경로 생성, 경로 보정, 경로 시각화
- `lattice/`: Lattice 지역 회피, 차선 행동, 장애물 회피 및 복귀
- `lattice/morai_merge/`: 고속도로 합류, 톨게이트, 회전교차로 양보 판단
- `fsm/`: 교차로 신호등 FSM 및 주차 미션 전환

원본 통합 저장소의 코드와 역할 분류는
[`lja8264_2026_programing-project`](https://github.com/lja8264-creator/lja8264_2026_programing-project)
를 기준으로 한다.
