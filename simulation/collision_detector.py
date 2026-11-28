from dataclasses import dataclass, asdict
from queue import Empty, SimpleQueue
from typing import Optional
import math
from simulation.carla_keeper import CARLAKeeper
import carla

@dataclass
class CollisionInfo:
    timestamp: float
    simulation_time_s: Optional[float]
    scenario_start_time_s: Optional[float]
    frame: int
    other_actor_id: int
    other_actor_type: str
    collision_part: str
    local_angle_deg: float
    ego_speed: float
    other_speed: float
    ego_velocity: dict
    other_velocity: dict
    normal_impulse: dict

class CollisionDetector:

    def __init__(self, carla_keeper: CARLAKeeper, ego, npc_actors=None):
        self.carla_keeper = carla_keeper
        self.ego = ego
        self.is_collided = False
        self.collision_info: Optional[CollisionInfo] = None
        self.scenario_start_time: Optional[float] = None
        self.remain_frame_after_collision = 20
        self.npc_collision_sensors = []
        self._npc_vehicle_collisions = SimpleQueue()
        self._setup_sensors(npc_actors or {})

    def set_scenario_start_time(self, start_time: float) -> None:
        start = float(start_time)
        if not math.isfinite(start):
            raise ValueError(f'scenario start time must be finite, got {start_time!r}')
        self.scenario_start_time = start

    def _setup_sensors(self, npc_actors):
        blueprint_library = self.carla_keeper.carla_world.get_blueprint_library()
        collision_sensor_bp = blueprint_library.find('sensor.other.collision')
        self.collision_sensor = self.carla_keeper.carla_world.spawn_actor(collision_sensor_bp, carla.Transform(), attach_to=self.ego)
        self.collision_sensor.listen(lambda event: self._on_collision(event))
        try:
            for (npc_idx, npc) in npc_actors.items():
                sensor = self.carla_keeper.carla_world.spawn_actor(collision_sensor_bp, carla.Transform(), attach_to=npc)
                self.npc_collision_sensors.append(sensor)
                sensor.listen(lambda event, idx=npc_idx: self._on_npc_collision(idx, event))
        except Exception:
            self.destroy()
            raise

    def _on_npc_collision(self, npc_idx, event):
        other = event.other_actor
        if other.id != self.ego.id and other.type_id.startswith('vehicle.'):
            self._npc_vehicle_collisions.put((npc_idx, float(event.timestamp)))

    def pop_npc_vehicle_collisions(self) -> dict[int, float]:
        collisions = {}
        while True:
            try:
                (npc_idx, timestamp) = self._npc_vehicle_collisions.get_nowait()
            except Empty:
                return collisions
            collisions[npc_idx] = max(timestamp, collisions.get(npc_idx, timestamp))

    def _on_collision(self, event):
        if not self.is_collided:
            try:
                self.collision_info = self._build_collision_info(event)
                info = self.collision_info
                sim_time_text = f'{info.simulation_time_s:.3f}s' if info.simulation_time_s is not None else 'unknown'
                print(f'Collision detected with {info.other_actor_type} (id={info.other_actor_id}) at scenario t={sim_time_text} (carla t={info.timestamp:.3f}s) | part={info.collision_part} (angle={info.local_angle_deg:.1f}°) | ego_speed={info.ego_speed:.2f} m/s, other_speed={info.other_speed:.2f} m/s')
            except Exception as e:
                print(f'Collision detected with {event.other_actor.type_id} at {event.timestamp} (详情解析失败: {e})')
        self.is_collided = True

    def _build_collision_info(self, event) -> CollisionInfo:
        other_actor = event.other_actor
        ego_vel = event.actor.get_velocity()
        other_vel = other_actor.get_velocity()
        (local_x, local_y) = self._other_actor_local_xy(event)
        angle_deg = math.degrees(math.atan2(local_y, local_x))
        part = self._classify_collision_part(angle_deg)
        timestamp = float(event.timestamp)
        start_time = self.scenario_start_time
        simulation_time_s: Optional[float] = None
        if start_time is not None:
            relative = timestamp - start_time
            if relative >= 0.0:
                simulation_time_s = relative
        return CollisionInfo(timestamp=timestamp, simulation_time_s=simulation_time_s, scenario_start_time_s=start_time, frame=int(event.frame), other_actor_id=int(other_actor.id), other_actor_type=str(other_actor.type_id), collision_part=part, local_angle_deg=round(angle_deg, 2), ego_speed=round(self._speed(ego_vel), 4), other_speed=round(self._speed(other_vel), 4), ego_velocity={'x': round(ego_vel.x, 4), 'y': round(ego_vel.y, 4), 'z': round(ego_vel.z, 4)}, other_velocity={'x': round(other_vel.x, 4), 'y': round(other_vel.y, 4), 'z': round(other_vel.z, 4)}, normal_impulse={'x': round(event.normal_impulse.x, 4), 'y': round(event.normal_impulse.y, 4), 'z': round(event.normal_impulse.z, 4)})

    @staticmethod
    def _speed(velocity) -> float:
        return math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)

    def _other_actor_local_xy(self, event):
        ego_transform = event.transform
        other_loc = event.other_actor.get_location()
        inv = ego_transform.get_inverse_matrix()
        (wx, wy, wz) = (other_loc.x, other_loc.y, other_loc.z)
        local_x = inv[0][0] * wx + inv[0][1] * wy + inv[0][2] * wz + inv[0][3]
        local_y = inv[1][0] * wx + inv[1][1] * wy + inv[1][2] * wz + inv[1][3]
        return (local_x, local_y)

    @staticmethod
    def _classify_collision_part(angle_deg: float) -> str:
        a = angle_deg
        if 0 <= a <= 60:
            return '右前方'
        elif 60 < a <= 120:
            return '右侧'
        elif 120 < a <= 180:
            return '右后方'
        elif -60 <= a < 0:
            return '左前方'
        elif -120 <= a < -60:
            return '左侧'
        elif -180 <= a < -120:
            return '左后方'
        return '未知'

    def get_collision_info(self) -> Optional[CollisionInfo]:
        return self.collision_info

    def get_collision_info_dict(self) -> Optional[dict]:
        if self.collision_info is None:
            return None
        return asdict(self.collision_info)

    def collision_occurred(self):
        if not self.is_collided:
            return False
        else:
            self.remain_frame_after_collision -= 1
            return self.remain_frame_after_collision < 0

    def destroy(self):
        for sensor in self.npc_collision_sensors:
            sensor.stop()
            sensor.destroy()
        self.npc_collision_sensors.clear()
        if self.collision_sensor is not None:
            self.collision_sensor.stop()
            self.collision_sensor.destroy()
            self.collision_sensor = None
