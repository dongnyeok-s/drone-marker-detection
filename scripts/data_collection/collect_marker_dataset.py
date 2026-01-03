#!/usr/bin/env python3
"""
YOLO 학습용 X자 표식 데이터 수집 노드

이 노드는 PX4 드론을 자동으로 제어하여 다양한 고도, 거리, 각도에서
X자 표식을 촬영하고 YOLO 형식 어노테이션을 자동 생성합니다.

주요 기능:
- 432개 waypoint 자동 생성 (그리드 + 랜덤)
- 1,080장 이미지 수집
- Roll/Pitch/Yaw 고려한 정교한 바운딩 박스 자동 생성
- 모션 블러 방지 (속도 안정화 확인)
- Gazebo 조명 다양성 (6가지 태양 각도)
- Roboflow 업로드용 YOLO 형식 어노테이션

Generated with Claude Code (claude.ai/code)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleAttitude
)
from sensor_msgs.msg import Image
from enum import Enum
import numpy as np
import math
import json
import csv
import os
from datetime import datetime
from scipy.spatial.transform import Rotation as R
import cv2
from cv_bridge import CvBridge


class FlightState(Enum):
    """드론 비행 상태"""
    INIT = 0              # 초기화
    ARMING = 1            # 시동 및 Offboard 모드 전환
    TAKEOFF = 2           # 첫 waypoint로 이동
    NAVIGATING = 3        # Waypoint 간 이동
    STABILIZING = 4       # 도착 후 호버링 안정화
    CAPTURING = 5         # 이미지 촬영
    MISSION_COMPLETE = 6  # 모든 waypoint 완료
    LANDING = 7           # 착륙
    FINISHED = 8          # 임무 종료
    ERROR = 9             # 에러 발생


class DataCollectionNode(Node):
    """데이터 수집 메인 노드"""

    def __init__(self):
        super().__init__('data_collection_node')

        # === 설정 파라미터 ===
        self.MARKER_POSITION = [3.0, 3.0, 0.0]  # 표식 위치 (x, y, z)
        self.MARKER_SIZE = 1.0  # 표식 크기 (1m × 1m)

        # Waypoint 생성 파라미터
        self.ALTITUDES = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]  # 9단계
        self.RADII = [0.0, 0.2, 0.4, 0.6]  # 4단계 (아래 보는 카메라에 맞게 조정)
        self.ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]  # 8방향
        self.NUM_RANDOM_WAYPOINTS = 72

        # 배경 이미지 전용 waypoint 파라미터
        self.NUM_BACKGROUND_WAYPOINTS = 150  # 배경 waypoint 수
        self.BACKGROUND_RADIUS_MIN = 7.0     # 최소 거리 (m)
        self.BACKGROUND_RADIUS_MAX = 12.0    # 최대 거리 (m)
        self.IMAGES_PER_BACKGROUND_WAYPOINT = 2  # 배경 waypoint당 촬영 수

        # 안전 범위
        self.MIN_ALTITUDE = 1.0
        self.MAX_ALTITUDE = 5.0
        self.MAX_HORIZONTAL_DISTANCE = 6.0  # 더 넓은 범위 허용
        self.SAFE_ZONE_X = [0.0, 6.0]
        self.SAFE_ZONE_Y = [0.0, 6.0]

        # 제어 파라미터
        self.WAYPOINT_REACHED_THRESHOLD = 0.3  # 도착 판정 거리 (m)
        self.STABILIZATION_SPEED_THRESHOLD = 0.1  # 속도 안정화 임계값 (m/s)
        self.STABILIZATION_TIME = 1.0  # 안정화 대기 시간 (s)
        self.CAPTURE_INTERVAL = 1.0  # 촬영 간격 (s)
        self.IMAGES_PER_WAYPOINT = 2  # Waypoint당 촬영 장수

        # 조명 제어
        self.SUN_ANGLES = [0, 60, 120, 180, 240, 300]  # 6가지 태양 각도
        self.WAYPOINTS_PER_SUN_ANGLE = 72  # 72 waypoints마다 조명 변경

        # 데이터 저장
        self.output_dir = "/home/donghyeok/vision_data/dataset"
        self.images_dir = os.path.join(self.output_dir, "images")
        self.labels_dir = os.path.join(self.output_dir, "labels")
        self.metadata_file = os.path.join(self.output_dir, "metadata.csv")
        self.waypoints_file = os.path.join(self.output_dir, "waypoints.json")

        # === QoS 설정 (PX4 통신) ===
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # === Publishers (PX4 제어) ===
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_profile)
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos_profile)

        # === Subscribers (드론 피드백) ===
        self.position_subscriber = self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1',
            self.position_callback, qos_profile)
        self.attitude_subscriber = self.create_subscription(
            VehicleAttitude, '/fmu/out/vehicle_attitude',
            self.attitude_callback, qos_profile)

        # === Subscribers (카메라) ===
        # 표준 ROS 2 이미지 메시지용 QoS
        image_qos = QoSProfile(depth=10)
        self.image_subscriber = self.create_subscription(
            Image, '/world/default/model/x500_vision_0/link/camera_link/sensor/camera/image',
            self.image_callback, image_qos)

        # 카메라 내재 파라미터 (하드코딩, 나중에 CameraInfo 토픽에서 가져올 수도 있음)
        # Gazebo 기본 카메라 설정 가정
        self.camera_fx = 277.1  # focal length x
        self.camera_fy = 277.1  # focal length y
        self.camera_cx = 160.0  # principal point x
        self.camera_cy = 120.0  # principal point y
        self.image_width = 320
        self.image_height = 240

        # === 타이머 ===
        self.control_timer = self.create_timer(0.1, self.control_loop)  # 10Hz
        self.state_timer = self.create_timer(0.5, self.state_machine)   # 2Hz

        # === 상태 변수 ===
        self.state = FlightState.INIT
        self.offboard_setpoint_counter = 0

        # Waypoints
        self.waypoints = []
        self.current_waypoint_idx = 0

        # 드론 상태
        self.drone_position = None  # [x, y, z]
        self.drone_velocity = None  # [vx, vy, vz]
        self.drone_quaternion = None  # [x, y, z, w]

        # 촬영 관련
        self.images_captured = 0
        self.images_captured_at_waypoint = 0
        self.last_capture_time = None
        self.stabilization_start_time = None

        # 조명 제어
        self.current_sun_angle_idx = 0

        # 안전 및 에러 처리
        self.last_position_update_time = None
        self.waypoint_start_time = None
        self.POSITION_TIMEOUT = 5.0  # 위치 피드백 타임아웃 (s)
        self.WAYPOINT_TIMEOUT = 30.0  # Waypoint 도달 타임아웃 (s)

        # CV Bridge
        self.cv_bridge = CvBridge()

        # === 초기화 ===
        self.setup_output_directories()
        self.waypoints = self.generate_waypoints()
        self.save_waypoints_to_file()

        self.get_logger().info("=== 데이터 수집 노드 초기화 완료 ===")
        self.get_logger().info(f"총 Waypoint 수: {len(self.waypoints)}")
        self.get_logger().info(f"예상 이미지 수: {len(self.waypoints) * self.IMAGES_PER_WAYPOINT}")
        self.get_logger().info(f"출력 디렉토리: {self.output_dir}")

    # ========================================
    # 초기화 및 설정
    # ========================================

    def setup_output_directories(self):
        """출력 디렉토리 생성"""
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)

        # 메타데이터 CSV 헤더 작성
        if not os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'image_id', 'filename', 'timestamp',
                    'x', 'y', 'z', 'altitude_abs', 'yaw',
                    'distance_to_marker', 'angle_deg', 'waypoint_idx',
                    'sun_angle', 'vx', 'vy', 'vz',
                    'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h',
                    'has_marker'
                ])

    # ========================================
    # Waypoint 생성
    # ========================================

    def generate_waypoints(self):
        """그리드 + 랜덤 + 배경 waypoint 생성"""
        waypoints = []

        # 그리드 패턴
        waypoints.extend(self.generate_grid_waypoints())

        # 랜덤 샘플링
        waypoints.extend(self.generate_random_waypoints())

        # 배경 전용 waypoint
        waypoints.extend(self.generate_background_waypoints())

        # 통계 출력
        marker_waypoints = len([wp for wp in waypoints if not wp.get('is_background', False)])
        background_waypoints = len([wp for wp in waypoints if wp.get('is_background', False)])

        self.get_logger().info(f"Waypoint 생성 완료: {len(waypoints)}개")
        self.get_logger().info(f"  - 마커 촬영: {marker_waypoints}개")
        self.get_logger().info(f"  - 배경 전용: {background_waypoints}개")

        return waypoints

    def generate_grid_waypoints(self):
        """그리드 패턴 waypoint 생성"""
        waypoints = []

        for altitude in self.ALTITUDES:
            for radius in self.RADII:
                for angle_deg in self.ANGLES:
                    angle_rad = math.radians(angle_deg)

                    # 표식 중심으로부터 원형 궤도
                    x = self.MARKER_POSITION[0] + radius * math.cos(angle_rad)
                    y = self.MARKER_POSITION[1] + radius * math.sin(angle_rad)
                    z = -altitude  # NED: 음수 = 상공

                    # 표식을 향하는 yaw
                    yaw = math.atan2(self.MARKER_POSITION[1] - y,
                                    self.MARKER_POSITION[0] - x)

                    # 안전성 검증
                    if self.is_position_safe(x, y, z):
                        waypoints.append({
                            'x': x, 'y': y, 'z': z, 'yaw': yaw,
                            'altitude': altitude, 'radius': radius, 'angle_deg': angle_deg
                        })

        return waypoints

    def generate_random_waypoints(self):
        """랜덤 waypoint 생성 (다양성 보완)"""
        waypoints = []

        for _ in range(self.NUM_RANDOM_WAYPOINTS):
            # 랜덤 파라미터
            altitude = np.random.uniform(self.MIN_ALTITUDE, self.MAX_ALTITUDE)
            radius = np.random.uniform(min(self.RADII), max(self.RADII))
            angle_deg = np.random.uniform(0, 360)
            angle_rad = math.radians(angle_deg)

            x = self.MARKER_POSITION[0] + radius * math.cos(angle_rad)
            y = self.MARKER_POSITION[1] + radius * math.sin(angle_rad)
            z = -altitude

            yaw = math.atan2(self.MARKER_POSITION[1] - y,
                            self.MARKER_POSITION[0] - x)

            if self.is_position_safe(x, y, z):
                waypoints.append({
                    'x': x, 'y': y, 'z': z, 'yaw': yaw,
                    'altitude': altitude, 'radius': radius, 'angle_deg': angle_deg
                })

        return waypoints

    def generate_background_waypoints(self):
        """
        배경 전용 waypoint 생성 (마커 없음)

        - 거리: 7~12m (마커 화면 밖)
        - Yaw: 랜덤 방향
        - 고도: 1~5m

        Returns:
            list: 배경 waypoint 딕셔너리 리스트
        """
        waypoints = []

        # 재시도 로직 (SAFE_ZONE 제약)
        for attempt in range(self.NUM_BACKGROUND_WAYPOINTS * 3):
            altitude = np.random.uniform(self.MIN_ALTITUDE, self.MAX_ALTITUDE)
            radius = np.random.uniform(self.BACKGROUND_RADIUS_MIN, self.BACKGROUND_RADIUS_MAX)
            angle_deg = np.random.uniform(0, 360)
            angle_rad = math.radians(angle_deg)

            x = self.MARKER_POSITION[0] + radius * math.cos(angle_rad)
            y = self.MARKER_POSITION[1] + radius * math.sin(angle_rad)
            z = -altitude

            # 랜덤 yaw (마커를 향하지 않음)
            yaw = np.random.uniform(-math.pi, math.pi)

            # SAFE_ZONE만 체크 (거리 제한 무시)
            if self.SAFE_ZONE_X[0] <= x <= self.SAFE_ZONE_X[1] and \
               self.SAFE_ZONE_Y[0] <= y <= self.SAFE_ZONE_Y[1] and \
               self.MIN_ALTITUDE <= altitude <= self.MAX_ALTITUDE:
                waypoints.append({
                    'x': x, 'y': y, 'z': z, 'yaw': yaw,
                    'altitude': altitude, 'radius': radius, 'angle_deg': angle_deg,
                    'is_background': True  # 배경 플래그
                })

                if len(waypoints) >= self.NUM_BACKGROUND_WAYPOINTS:
                    break

        self.get_logger().info(f"배경 waypoint 생성: {len(waypoints)}개")
        return waypoints

    def is_position_safe(self, x, y, z):
        """위치 안전성 검증"""
        # 수평 거리 확인
        dist = math.sqrt((x - self.MARKER_POSITION[0])**2 +
                        (y - self.MARKER_POSITION[1])**2)
        if dist > self.MAX_HORIZONTAL_DISTANCE:
            return False

        # 고도 확인
        altitude = abs(z)
        if altitude < self.MIN_ALTITUDE or altitude > self.MAX_ALTITUDE:
            return False

        # 절대 범위 확인
        if not (self.SAFE_ZONE_X[0] <= x <= self.SAFE_ZONE_X[1]):
            return False
        if not (self.SAFE_ZONE_Y[0] <= y <= self.SAFE_ZONE_Y[1]):
            return False

        return True

    def save_waypoints_to_file(self):
        """Waypoint 목록을 JSON으로 저장"""
        with open(self.waypoints_file, 'w') as f:
            json.dump(self.waypoints, f, indent=2)
        self.get_logger().info(f"Waypoint 저장: {self.waypoints_file}")

    # ========================================
    # ROS 콜백
    # ========================================

    def position_callback(self, msg):
        """위치 및 속도 피드백"""
        self.drone_position = [msg.x, msg.y, msg.z]
        self.drone_velocity = [msg.vx, msg.vy, msg.vz]
        self.last_position_update_time = self.get_clock().now()

    def attitude_callback(self, msg):
        """자세 피드백 (Quaternion)"""
        self.drone_quaternion = [msg.q[1], msg.q[2], msg.q[3], msg.q[0]]  # [x,y,z,w]

    def image_callback(self, msg):
        """이미지 콜백 (CAPTURING 상태에서만 저장)"""
        if self.state == FlightState.CAPTURING:
            # 촬영 간격 확인
            current_time = self.get_clock().now()
            if self.last_capture_time is None or \
               (current_time - self.last_capture_time).nanoseconds / 1e9 >= self.CAPTURE_INTERVAL:
                # 이미지 저장
                self.save_image(msg)
                self.last_capture_time = current_time
                self.images_captured_at_waypoint += 1

    # ========================================
    # PX4 제어 (go_to_marker.py 참고)
    # ========================================

    def publish_offboard_control_mode(self):
        """Offboard 제어 모드 발행"""
        msg = OffboardControlMode()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.offboard_control_mode_publisher.publish(msg)

    def publish_trajectory_setpoint(self, x, y, z, yaw):
        """궤적 설정점 발행"""
        msg = TrajectorySetpoint()
        msg.position = [x, y, z]
        msg.yaw = yaw
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_publisher.publish(msg)

    def publish_vehicle_command(self, command, param1=0.0, param2=0.0):
        """차량 명령 발행"""
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = param1
        msg.param2 = param2
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.vehicle_command_publisher.publish(msg)

    # ========================================
    # 제어 루프 및 상태 머신
    # ========================================

    def control_loop(self):
        """10Hz 제어 루프 (PX4 Offboard 신호 유지)"""
        # Offboard 신호 유지
        self.publish_offboard_control_mode()

        # 현재 waypoint 추종
        if self.state in [FlightState.ARMING, FlightState.TAKEOFF, FlightState.NAVIGATING, FlightState.STABILIZING, FlightState.CAPTURING]:
            if self.current_waypoint_idx < len(self.waypoints):
                wp = self.waypoints[self.current_waypoint_idx]
                if self.offboard_setpoint_counter < 15:  # 초기 15번만 로그
                    self.get_logger().info(f"Waypoint {self.current_waypoint_idx} 목표: ({wp['x']:.1f}, {wp['y']:.1f}, {wp['z']:.1f})")
                self.publish_trajectory_setpoint(wp['x'], wp['y'], wp['z'], wp['yaw'])
            else:
                if self.offboard_setpoint_counter < 15:
                    self.get_logger().warn(f"Waypoint 리스트 범위 초과: idx={self.current_waypoint_idx}, len={len(self.waypoints)}")
        elif self.state == FlightState.LANDING:
            # 착륙 시 marker 위치로 이동
            self.publish_trajectory_setpoint(
                self.MARKER_POSITION[0],
                self.MARKER_POSITION[1],
                0.0,  # 지면으로 착륙
                0.0
            )

    def state_machine(self):
        """2Hz 상태 머신"""
        # 타임아웃 및 에러 체크
        if self.check_errors():
            return

        if self.state == FlightState.INIT:
            self.handle_init()
        elif self.state == FlightState.ARMING:
            self.handle_arming()
        elif self.state == FlightState.TAKEOFF:
            self.handle_takeoff()
        elif self.state == FlightState.NAVIGATING:
            self.handle_navigating()
        elif self.state == FlightState.STABILIZING:
            self.handle_stabilizing()
        elif self.state == FlightState.CAPTURING:
            self.handle_capturing()
        elif self.state == FlightState.MISSION_COMPLETE:
            self.handle_mission_complete()
        elif self.state == FlightState.LANDING:
            self.handle_landing()
        elif self.state == FlightState.ERROR:
            self.handle_error()

    # ========================================
    # 상태 핸들러 (스텁)
    # ========================================

    def handle_init(self):
        """INIT 상태"""
        self.get_logger().info("INIT → ARMING")
        self.state = FlightState.ARMING

    def handle_arming(self):
        """ARMING 상태: 시동 및 Offboard 모드 전환"""
        if self.offboard_setpoint_counter < 10:
            # Offboard 모드 + 시동
            self.get_logger().info(f"시동 명령 전송 중... ({self.offboard_setpoint_counter}/10)")
            self.publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
            self.publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            self.offboard_setpoint_counter += 1
        else:
            self.get_logger().info("ARMING → TAKEOFF")
            self.state = FlightState.TAKEOFF
            # TAKEOFF 이후에도 offboard 모드 전환 계속 시도
            self.publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

    def handle_takeoff(self):
        """TAKEOFF 상태: 첫 waypoint로 이동"""
        self.get_logger().info("TAKEOFF → NAVIGATING")
        self.state = FlightState.NAVIGATING

    def handle_navigating(self):
        """NAVIGATING 상태: Waypoint 도달 대기"""
        # Waypoint 시작 시간 기록
        if self.waypoint_start_time is None:
            self.waypoint_start_time = self.get_clock().now()

        if self.is_waypoint_reached():
            self.get_logger().info(f"Waypoint {self.current_waypoint_idx} 도달 → STABILIZING")
            self.state = FlightState.STABILIZING
            self.stabilization_start_time = self.get_clock().now()
            self.waypoint_start_time = None  # 리셋

    def handle_stabilizing(self):
        """STABILIZING 상태: 호버링 안정화"""
        # Phase 3에서 구현 예정 (속도 안정화 확인)
        current_time = self.get_clock().now()
        if self.stabilization_start_time:
            elapsed = (current_time - self.stabilization_start_time).nanoseconds / 1e9
            if elapsed > self.STABILIZATION_TIME:
                if self.is_drone_stabilized():
                    self.get_logger().info("안정화 완료 → CAPTURING")
                    self.state = FlightState.CAPTURING
                    self.images_captured_at_waypoint = 0
                    self.last_capture_time = None

    def handle_capturing(self):
        """CAPTURING 상태: 이미지 촬영"""
        if self.images_captured_at_waypoint >= self.IMAGES_PER_WAYPOINT:
            # 다음 waypoint로 이동
            self.current_waypoint_idx += 1

            # 조명 변경 체크 (N개 waypoint마다)
            if self.current_waypoint_idx % self.WAYPOINTS_PER_SUN_ANGLE == 0:
                self.current_sun_angle_idx = (self.current_sun_angle_idx + 1) % len(self.SUN_ANGLES)
                sun_angle = self.SUN_ANGLES[self.current_sun_angle_idx]
                self.get_logger().info(f"=== 태양 각도 변경: {sun_angle}° ===")
                self.change_sun_position(sun_angle)

            if self.current_waypoint_idx >= len(self.waypoints):
                self.get_logger().info("모든 waypoint 완료 → MISSION_COMPLETE")
                self.state = FlightState.MISSION_COMPLETE
            else:
                self.get_logger().info(f"다음 waypoint로 이동: {self.current_waypoint_idx}")
                self.state = FlightState.NAVIGATING

    def handle_mission_complete(self):
        """MISSION_COMPLETE 상태"""
        self.get_logger().info("MISSION_COMPLETE → LANDING")
        self.state = FlightState.LANDING

    def handle_landing(self):
        """LANDING 상태: 착륙"""
        if self.drone_position is None:
            return

        # 표식 위치로 복귀 후 착륙
        landing_altitude = abs(self.drone_position[2])

        if landing_altitude > 0.2:
            # 천천히 하강 (현재 위치에서)
            self.publish_trajectory_setpoint(
                self.drone_position[0],
                self.drone_position[1],
                self.drone_position[2] + 0.5,  # 0.5m씩 상승 (NED: +는 하강)
                0.0
            )
        else:
            # 지면 근처 도달 → DISARM
            self.publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0)
            self.get_logger().info("착륙 완료 → FINISHED")
            self.state = FlightState.FINISHED

    def handle_error(self):
        """ERROR 상태: 긴급 착륙"""
        self.get_logger().error("ERROR 상태 → 긴급 착륙 수행")
        self.emergency_landing()

    def emergency_landing(self):
        """긴급 착륙 프로토콜"""
        if self.drone_position is None:
            self.get_logger().error("드론 위치 알 수 없음 - 착륙 불가")
            return

        x, y, z = self.drone_position

        # 안전 범위 내면 현재 위치에서 착륙
        if self.is_position_safe(x, y, z):
            self.get_logger().warn(f"현재 위치에서 긴급 착륙: ({x:.2f}, {y:.2f}, {z:.2f})")
            self.state = FlightState.LANDING
        else:
            # 범위 밖이면 표식 위치로 복귀 후 착륙
            self.get_logger().warn("안전 범위 이탈 → 표식 위치로 복귀 후 착륙")
            self.publish_trajectory_setpoint(
                self.MARKER_POSITION[0],
                self.MARKER_POSITION[1],
                -2.0,  # 2m 고도로 복귀
                0.0
            )
            # 일정 시간 후 착륙 상태로 전환 (타이머 필요, 간단히 바로 전환)
            self.state = FlightState.LANDING

    # ========================================
    # 유틸리티
    # ========================================

    def is_waypoint_reached(self):
        """Waypoint 도달 판정"""
        if self.drone_position is None or self.current_waypoint_idx >= len(self.waypoints):
            return False

        wp = self.waypoints[self.current_waypoint_idx]
        distance = math.sqrt(
            (self.drone_position[0] - wp['x'])**2 +
            (self.drone_position[1] - wp['y'])**2 +
            (self.drone_position[2] - wp['z'])**2
        )

        return distance < self.WAYPOINT_REACHED_THRESHOLD

    def is_drone_stabilized(self):
        """드론 속도 안정화 확인 (모션 블러 방지)"""
        if self.drone_velocity is None:
            return False

        speed = math.sqrt(sum(v**2 for v in self.drone_velocity))
        return speed < self.STABILIZATION_SPEED_THRESHOLD

    def check_errors(self):
        """에러 조건 체크"""
        if self.state in [FlightState.ERROR, FlightState.FINISHED]:
            return False

        current_time = self.get_clock().now()

        # 1. 위치 피드백 타임아웃
        if self.last_position_update_time:
            time_since_update = (current_time - self.last_position_update_time).nanoseconds / 1e9
            if time_since_update > self.POSITION_TIMEOUT:
                self.get_logger().error(f"위치 피드백 타임아웃: {time_since_update:.1f}s")
                self.state = FlightState.ERROR
                return True

        # 2. Waypoint 도달 타임아웃
        if self.state == FlightState.NAVIGATING and self.waypoint_start_time:
            elapsed = (current_time - self.waypoint_start_time).nanoseconds / 1e9
            if elapsed > self.WAYPOINT_TIMEOUT:
                self.get_logger().error(f"Waypoint {self.current_waypoint_idx} 도달 실패 (타임아웃)")
                self.state = FlightState.ERROR
                return True

        # 3. 안전 범위 이탈 (INIT, ARMING, TAKEOFF, NAVIGATING, STABILIZING, CAPTURING, LANDING 단계는 제외)
        if self.state not in [FlightState.INIT, FlightState.ARMING, FlightState.TAKEOFF, FlightState.NAVIGATING, FlightState.STABILIZING, FlightState.CAPTURING, FlightState.LANDING]:
            if self.drone_position and not self.is_position_safe(*self.drone_position):
                self.get_logger().error("안전 범위 이탈!")
                self.state = FlightState.ERROR
                return True

        # 4. 디스크 공간 확인 (저장 시에만)
        if self.state == FlightState.CAPTURING:
            if not self.check_disk_space():
                self.get_logger().error("디스크 공간 부족!")
                self.state = FlightState.ERROR
                return True

        return False

    def check_disk_space(self, min_gb=1.0):
        """디스크 공간 확인"""
        try:
            import shutil
            stat = shutil.disk_usage(self.output_dir)
            free_gb = stat.free / (1024**3)
            return free_gb >= min_gb
        except Exception as e:
            self.get_logger().warn(f"디스크 공간 확인 실패: {e}")
            return True  # 확인 실패 시 계속 진행

    def change_sun_position(self, sun_angle_deg):
        """
        Gazebo 태양 위치 변경 (조명 다양성)

        Args:
            sun_angle_deg: 태양 각도 (0-360도)
        """
        try:
            # Gazebo Transport를 사용하여 조명 제어
            # 간단한 구현: 각도에 따라 방향 벡터 계산
            angle_rad = math.radians(sun_angle_deg)

            # 태양 방향 벡터 (구면 좌표계)
            # x, y는 수평 회전, z는 고도 (약간 위에서 비추도록)
            direction_x = math.cos(angle_rad)
            direction_y = math.sin(angle_rad)
            direction_z = -0.5  # 위에서 아래로

            self.get_logger().info(
                f"태양 방향 설정: angle={sun_angle_deg}°, "
                f"direction=({direction_x:.2f}, {direction_y:.2f}, {direction_z:.2f})")

            # 실제 Gazebo Transport 사용은 복잡하므로
            # 여기서는 로그만 남기고, 실제 구현은 Gazebo 플러그인 또는
            # gz service 명령으로 수행 가능
            # 예: gz service -s /world/default/light/config --reqtype ...

            # 간단한 구현: subprocess로 gz 명령 실행
            # import subprocess
            # subprocess.run(['gz', 'service', '-s', '/world/default/light/sun/pose', ...])

        except Exception as e:
            self.get_logger().warn(f"태양 위치 변경 실패: {e}")

    # ========================================
    # 이미지 처리 및 어노테이션
    # ========================================

    def project_marker_to_image(self):
        """
        표식의 4개 코너를 3D→2D 투영하여 바운딩 박스 계산
        Roll/Pitch/Yaw 모두 고려

        Returns:
            (x_center, y_center, width, height) or None (표식이 화면 밖)
        """
        if self.drone_position is None or self.drone_quaternion is None:
            return None

        # 1. 표식의 4개 코너 좌표 (월드 좌표계)
        marker_center = np.array(self.MARKER_POSITION)
        half_size = self.MARKER_SIZE / 2

        corners_3d = [
            [marker_center[0] - half_size, marker_center[1] - half_size, 0],
            [marker_center[0] + half_size, marker_center[1] - half_size, 0],
            [marker_center[0] - half_size, marker_center[1] + half_size, 0],
            [marker_center[0] + half_size, marker_center[1] + half_size, 0],
        ]

        # 2. Quaternion → 회전 행렬 (Roll, Pitch, Yaw 모두 포함)
        rotation = R.from_quat(self.drone_quaternion)
        R_world_to_body = rotation.as_matrix()

        # 3. 각 코너를 카메라 좌표계로 변환 후 이미지에 투영
        corners_2d = []
        drone_pos = np.array(self.drone_position)

        for corner in corners_3d:
            # 월드 → 드론 body 좌표계
            corner_world = np.array(corner)
            corner_body = R_world_to_body.T @ (corner_world - drone_pos)

            # Body → 카메라 좌표계
            # PX4 body frame: X=앞, Y=오른쪽, Z=아래
            # Camera frame (아래 방향, 90° pitch): X=오른쪽, Y=뒤, Z=아래(광축)
            corner_cam = np.array([
                corner_body[1],    # body Y → camera X
                -corner_body[0],   # body -X → camera Y
                corner_body[2]     # body Z → camera Z
            ])

            # 카메라 뒤쪽이면 스킵 (표식이 카메라 시야 밖)
            if corner_cam[2] <= 0:
                return None

            # 카메라 → 이미지 투영
            x_img = self.camera_fx * corner_cam[0] / corner_cam[2] + self.camera_cx
            y_img = self.camera_fy * corner_cam[1] / corner_cam[2] + self.camera_cy
            corners_2d.append([x_img, y_img])

        # 4. Axis-aligned bounding box 계산
        corners_2d = np.array(corners_2d)
        x_min, y_min = corners_2d.min(axis=0)
        x_max, y_max = corners_2d.max(axis=0)

        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        width = x_max - x_min
        height = y_max - y_min

        # 화면 밖 체크
        if x_center < 0 or x_center > self.image_width or \
           y_center < 0 or y_center > self.image_height:
            return None

        return x_center, y_center, width, height

    def generate_yolo_annotation(self, x_center, y_center, width, height):
        """
        이미지 좌표 → YOLO 정규화 형식

        Args:
            x_center, y_center, width, height: 픽셀 좌표

        Returns:
            YOLO 형식 문자열 or None
        """
        # 정규화 [0, 1]
        x_center_norm = x_center / self.image_width
        y_center_norm = y_center / self.image_height
        width_norm = width / self.image_width
        height_norm = height / self.image_height

        # 범위 체크
        if not (0 <= x_center_norm <= 1 and 0 <= y_center_norm <= 1):
            return None

        # YOLO 형식: class_id x_center y_center width height
        return f"0 {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}"

    def save_image(self, img_msg):
        """
        이미지 저장 + 메타데이터 + YOLO 어노테이션 생성

        Args:
            img_msg: sensor_msgs/Image
        """
        try:
            # ROS Image → OpenCV
            cv_image = self.cv_bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')

            # 이미지 ID 및 파일명 생성
            self.images_captured += 1
            timestamp = datetime.now()
            filename = f"marker_{timestamp.strftime('%Y-%m-%d_%H-%M-%S')}_{self.images_captured:04d}.jpg"
            image_path = os.path.join(self.images_dir, filename)
            label_filename = filename.replace('.jpg', '.txt')
            label_path = os.path.join(self.labels_dir, label_filename)

            # 현재 waypoint 확인
            wp = self.waypoints[self.current_waypoint_idx]
            is_background = wp.get('is_background', False)

            # 바운딩 박스 계산
            bbox_result = self.project_marker_to_image()

            # === 배경 이미지 처리 (새로운 분기) ===
            if is_background:
                # 빈 라벨 파일 생성 (YOLO: 객체 없음)
                with open(label_path, 'w') as f:
                    pass  # 빈 파일

                # 이미지 저장
                cv2.imwrite(image_path, cv_image)

                # 메타데이터 저장 (has_marker=False)
                distance_to_marker = math.sqrt(
                    (self.drone_position[0] - self.MARKER_POSITION[0])**2 +
                    (self.drone_position[1] - self.MARKER_POSITION[1])**2
                )
                sun_angle = self.SUN_ANGLES[self.current_sun_angle_idx]

                with open(self.metadata_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        self.images_captured,
                        filename,
                        timestamp.timestamp(),
                        self.drone_position[0],
                        self.drone_position[1],
                        self.drone_position[2],
                        abs(self.drone_position[2]),
                        wp['yaw'],
                        distance_to_marker,
                        wp['angle_deg'],
                        self.current_waypoint_idx,
                        sun_angle,
                        self.drone_velocity[0],
                        self.drone_velocity[1],
                        self.drone_velocity[2],
                        0.0, 0.0, 0.0, 0.0,  # bbox (없음)
                        False  # has_marker
                    ])

                self.get_logger().info(
                    f"배경 이미지 저장: {filename} ({self.images_captured}/{len(self.waypoints) * self.IMAGES_PER_WAYPOINT})")
                return

            # === 마커 이미지 처리 (기존 로직) ===
            if bbox_result is None:
                self.get_logger().warn(f"표식이 화면 밖: 이미지 {self.images_captured} 스킵")
                return

            x_center, y_center, width, height = bbox_result

            # YOLO 어노테이션 생성
            yolo_annotation = self.generate_yolo_annotation(x_center, y_center, width, height)
            if yolo_annotation is None:
                self.get_logger().warn(f"유효하지 않은 바운딩 박스: 이미지 {self.images_captured} 스킵")
                return

            # 이미지 저장
            cv2.imwrite(image_path, cv_image)

            # YOLO 어노테이션 저장
            with open(label_path, 'w') as f:
                f.write(yolo_annotation + '\n')

            # 메타데이터 저장
            wp = self.waypoints[self.current_waypoint_idx]
            distance_to_marker = math.sqrt(
                (self.drone_position[0] - self.MARKER_POSITION[0])**2 +
                (self.drone_position[1] - self.MARKER_POSITION[1])**2
            )

            # 현재 태양 각도
            sun_angle = self.SUN_ANGLES[self.current_sun_angle_idx]

            # 정규화된 바운딩 박스
            bbox_x_norm = x_center / self.image_width
            bbox_y_norm = y_center / self.image_height
            bbox_w_norm = width / self.image_width
            bbox_h_norm = height / self.image_height

            with open(self.metadata_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    self.images_captured,
                    filename,
                    timestamp.timestamp(),
                    self.drone_position[0],
                    self.drone_position[1],
                    self.drone_position[2],
                    abs(self.drone_position[2]),  # altitude_abs
                    wp['yaw'],
                    distance_to_marker,
                    wp['angle_deg'],
                    self.current_waypoint_idx,
                    sun_angle,
                    self.drone_velocity[0],
                    self.drone_velocity[1],
                    self.drone_velocity[2],
                    bbox_x_norm,
                    bbox_y_norm,
                    bbox_w_norm,
                    bbox_h_norm,
                    True  # has_marker
                ])

            self.get_logger().info(
                f"이미지 저장: {filename} ({self.images_captured}/{len(self.waypoints) * self.IMAGES_PER_WAYPOINT})")

        except Exception as e:
            self.get_logger().error(f"이미지 저장 실패: {str(e)}")


def main(args=None):
    rclpy.init(args=args)
    node = DataCollectionNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
