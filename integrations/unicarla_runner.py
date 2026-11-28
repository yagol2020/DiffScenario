from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import random
import time
import carla
from diffscenario._ego_route import validate_ego_route
from integrations.base import AbsADSRunner
from integrations.paths import external_path
from my_utils.utils import load_config, resolve_project_path
ADS_CONFIGS = {'interfuser': {'carla_version': '0.9.10.1', 'blueprint': 'vehicle.lincoln.mkz2017', 'role_name': 'hero'}, 'lead': {'carla_version': '0.9.15', 'blueprint': 'vehicle.lincoln.mkz_2020', 'role_name': 'hero'}, 'autoware': {'carla_version': '0.9.16', 'blueprint': 'vehicle.tesla.model3', 'role_name': 'autoware_v1'}}

def get_ads_config(name):
    if name not in ADS_CONFIGS:
        raise ValueError(f'不支持的被测 ADS: {name}')
    return {**ADS_CONFIGS[name], **load_config().get('ads', {}).get(name, {})}

def validate_ads_setup(name, town_name, carla_port):
    config = get_ads_config(name)
    if name != 'autoware':
        return []
    if int(carla_port) != 2000:
        raise ValueError('UniCarlaADS Autoware 当前要求 --carla_port 2000')
    assets = resolve_project_path(config.get('assets_dir') or external_path('unicarla_ads_root') / 'autoware_carla_launch')
    map_root = resolve_project_path(os.environ.get('DIFFSCENARIO_AUTOWARE_MAP_ROOT') or config.get('map_root') or assets / 'carla_map')
    map_dir = map_root / town_name
    for filename in ('lanelet2_map.osm', 'pointcloud_map.pcd', 'map_projector_info.yaml'):
        if not (map_dir / filename).is_file():
            raise FileNotFoundError(f'Autoware 地图文件缺失: {map_dir / filename}')
    if not (assets / 'autoware_data').is_dir():
        raise FileNotFoundError(f"Autoware 模型目录缺失: {assets / 'autoware_data'}")
    return [f"{assets / 'autoware_data'}:/opt/autoware_carla_launch/autoware_data", f'{map_dir}:/opt/autoware_carla_launch/carla_map/{town_name}:ro']

@lru_cache(maxsize=1)
def _load_ads_class():
    path = external_path('unicarla_ads_root') / 'service.py'
    if not path.is_file():
        raise FileNotFoundError(f'找不到 UniCarlaADS 接口: {path}')
    spec = importlib.util.spec_from_file_location('diffscenario_unicarla_service', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class ScenarioADS(module.ADS):

        def __init__(self, *args, town_name, **kwargs):
            super().__init__(*args, **kwargs)
            self.town_name = town_name

        def _extra_run_args(self):
            args = super()._extra_run_args()
            if self.name == 'autoware':
                args.extend(['--env', f'CARLA_MAP_NAME={self.town_name}', '--env', f'CARLA_MAP_PATH=/opt/autoware_carla_launch/carla_map/{self.town_name}'])
            return args
    return ScenarioADS

class UniCarlaADSRunner(AbsADSRunner):

    def __init__(self, name, carla_keeper):
        super().__init__({}, carla_keeper, inside_control_flag=False)
        volumes = validate_ads_setup(name, carla_keeper.town_name, carla_keeper.carla_port)
        self.name = name
        self.config = get_ads_config(name)
        self._last_step_time = None
        self._ego_route = None
        self.autoware_control_frames = 0
        self.ego_route_status = 'missing'
        self.ads = _load_ads_class()(name, town_name=carla_keeper.town_name, port=int(load_config().get('ads', {}).get('port', 8080)), image=self.config.get('image'), container_name=f'diffscenario-{name}-{carla_keeper.carla_port}', volumes=volumes)

    def initialize(self, ego, ego_sp, ego_dp):
        self._ego_route = None
        self.autoware_control_frames = 0
        self.ego_route_status = 'missing'
        route = [{'x': transform.location.x, 'y': transform.location.y, 'z': transform.location.z, 'yaw': transform.rotation.yaw} for transform in (ego_sp, ego_dp)]
        try:
            print(f'[{self.name}] 正在初始化 ADS 容器')
            self.ads.init(initialize_timeout=float(self.config.get('initialize_timeout', 900.0 if self.name == 'autoware' else 300.0)))
            print(f'[{self.name}] 正在部署 ego={ego.id}')
            deployment = self.ads.deploy(ego_actor_id=ego.id, route=route, carla_port=self.carla_keeper.carla_port, timeout=float(self.config.get('deploy_timeout', 600.0)))
            if self.name == 'autoware':
                deployed_map = deployment.get('map') or ''
                if Path(deployed_map).name != self.carla_keeper.town_name:
                    raise RuntimeError(f'Autoware 部署地图不符: {deployed_map}')
                print(f'[autoware] CARLA 地图已确认: {deployed_map}')
            self._last_step_time = None
            print(f'[{self.name}] ADS 已就绪')
        except BaseException:
            self.cleanup()
            raise

    def process_each_step(self):
        if self.name == 'autoware':
            interval = self.carla_keeper.fixed_delta_seconds * max(1.0, float(os.environ.get('UNICARLA_AUTOWARE_TICK_SCALE', '1')))
            if self._last_step_time is not None:
                remaining = interval - (time.monotonic() - self._last_step_time)
                if remaining > 0:
                    time.sleep(remaining)
            self._last_step_time = time.monotonic()

    def run_control(self):
        snapshot = self.carla_keeper.carla_world.get_snapshot()
        frame = snapshot.frame
        self._ego_route = None
        result = self.ads.step(frame, timeout=float(self.config.get('step_timeout', 30.0)))
        if result['frame_id'] != frame:
            raise RuntimeError(f"ADS 返回帧 {result['frame_id']}，与当前 CARLA 帧 {frame} 不一致")
        if self.name == 'autoware' and result.get('autoware') is not None:
            self.autoware_control_frames += 1
        if result.get('ego_route') is not None:
            (self._ego_route, self.ego_route_status) = validate_ego_route(result['ego_route'], snapshot.timestamp.elapsed_seconds)
        else:
            self.ego_route_status = 'missing'
        return carla.VehicleControl(**result['control'])

    def get_ego_route(self):
        return self._ego_route

    def save_video(self, video_save_path):
        path = Path(video_save_path)
        return self.ads.download_gui(output_dir=str(path.parent), filename=path.name)

    def cleanup(self):
        self.ads.close()

def create_ads_runner_and_ego(carla_keeper, name, preferred_sp):
    runner = UniCarlaADSRunner(name, carla_keeper)
    config = runner.config
    blueprint = carla_keeper.carla_world.get_blueprint_library().find(config['blueprint'])
    blueprint.set_attribute('role_name', config['role_name'])
    candidates = list(carla_keeper.get_spawn_points())
    random.shuffle(candidates)
    for transform in [preferred_sp, *candidates]:
        ego = carla_keeper.carla_world.try_spawn_actor(blueprint, transform)
        if ego is not None:
            return (runner, ego, transform)
    raise RuntimeError(f'{name}: 所有出生点均无法创建 ego')
