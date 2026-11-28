import subprocess
import time
from importlib import metadata
import carla
CARLA_CLIENT_TIMEOUT_SECONDS = 60.0
CARLA_STARTUP_GRACE_SECONDS = 10
CARLA_READY_RETRIES = 6
CARLA_READY_RETRY_DELAY_SECONDS = 5
CARLA_READY_TICKS = 3

class CARLAKeeper:

    def __init__(self, fixed_delta_seconds: float | str, carla_version: str | float | None=None, carla_port: int | str=2000):
        initial_town_name = None
        if isinstance(fixed_delta_seconds, str):
            if not isinstance(carla_version, (int, float)):
                raise TypeError('fixed_delta_seconds is required for legacy town-first construction')
            if not isinstance(carla_port, str):
                raise TypeError('carla_version is required for legacy town-first construction')
            initial_town_name = fixed_delta_seconds
            fixed_delta_seconds = carla_version
            carla_version = carla_port
            carla_port = 2000
        if carla_version is None:
            raise TypeError('carla_version is required')
        self.town_name = None
        self.fixed_delta_seconds = fixed_delta_seconds
        self.carla_version = carla_version
        self.carla_port = int(carla_port)
        self.container_name = f'carla-sim-{self.carla_port}'
        self._check_carla_pip_version()
        self._kill_carla()
        self._start_carla_docker()
        self._setup_carla()
        if initial_town_name is not None:
            self.change_map(initial_town_name)

    def change_map(self, town_name):
        self.town_name = town_name
        self.carla_world = self.carla_client.load_world(self.town_name)
        world_settings = self.carla_world.get_settings()
        world_settings.synchronous_mode = True
        world_settings.fixed_delta_seconds = self.fixed_delta_seconds
        self.carla_world.apply_settings(world_settings)
        self._warmup_world()
        print(f'切换CARLA地图到{self.town_name}')

    def _check_carla_pip_version(self):
        installed_version = getattr(carla, '__version__', None)
        if installed_version is None:
            installed_version = metadata.version('carla')
        expected = '0.9.10' if self.carla_version == '0.9.10.1' else self.carla_version
        if installed_version != expected:
            raise RuntimeError(f'CARLA Python API {installed_version} 与服务端 {self.carla_version} 不匹配；请使用安装了 carla=={expected} 的 Python 环境')

    def _start_carla_docker(self):
        command = ['docker', 'run', '-d', '--name', self.container_name, '--net', 'host', '--runtime', 'nvidia', '--gpus', 'all', '--privileged', '--shm-size=2g', '--env', 'DISPLAY=']
        if self.carla_version == '0.9.10.1':
            command += ['--env', 'SDL_VIDEODRIVER=offscreen']
        command += [f'carlasim/carla:{self.carla_version}', './CarlaUE4.sh', f'-world-port={self.carla_port}', '-opengl' if self.carla_version == '0.9.10.1' else '-RenderOffScreen', '-nosound']
        subprocess.run(command, check=True)
        time.sleep(CARLA_STARTUP_GRACE_SECONDS)

    def _kill_carla(self):
        print(f'_kill_carla: 关闭carla容器 {self.container_name}')
        subprocess.run(['docker', 'rm', '-f', self.container_name])
        time.sleep(5)

    def _setup_carla(self):
        self.carla_client = carla.Client('localhost', self.carla_port)
        self.carla_client.set_timeout(CARLA_CLIENT_TIMEOUT_SECONDS)
        last_error = None
        for attempt in range(1, CARLA_READY_RETRIES + 1):
            try:
                self.carla_world = self.carla_client.get_world()
                world_settings = self.carla_world.get_settings()
                world_settings.synchronous_mode = True
                world_settings.fixed_delta_seconds = self.fixed_delta_seconds
                self.carla_world.apply_settings(world_settings)
                self._warmup_world()
                return
            except Exception as exc:
                last_error = exc
                print(f'CARLA not ready ({attempt}/{CARLA_READY_RETRIES}): {exc}')
                time.sleep(CARLA_READY_RETRY_DELAY_SECONDS)
        raise RuntimeError(f'CARLA did not become ready: {last_error}')

    def _warmup_world(self):
        for _ in range(CARLA_READY_TICKS):
            self.carla_world.tick(CARLA_CLIENT_TIMEOUT_SECONDS)

    def world_tick(self, timeout_seconds=CARLA_CLIENT_TIMEOUT_SECONDS):
        self.carla_world.tick(timeout_seconds)

    def get_timestamp(self) -> carla.Timestamp:
        return self.carla_world.get_snapshot().timestamp

    def get_spawn_points(self):
        return self.carla_world.get_map().get_spawn_points()

    def get_default_vehicle_blueprints(self, role_name='ego'):
        bp = self.carla_world.get_blueprint_library().filter('vehicle.tesla.model3')[0]
        bp.set_attribute('role_name', role_name)
        return bp

    def cleanup(self):
        self.carla_world = None
        self.carla_client = None
        self._kill_carla()

    def safe_cleanup(self):
        try:
            self.carla_world = None
            self.carla_client = None
            self._kill_carla()
        except Exception:
            self._force_kill_container(self.container_name)

    @staticmethod
    def _force_kill_container(container_name='carla-sim-2000'):
        subprocess.run(['docker', 'rm', '-f', container_name], capture_output=True)
        time.sleep(5)

    @classmethod
    def rebuild(cls, fixed_delta_seconds, carla_version, town_name, max_retries=3, carla_port=2000):
        container_name = f'carla-sim-{int(carla_port)}'
        for i in range(max_retries):
            try:
                keeper = cls(fixed_delta_seconds, carla_version, carla_port=carla_port)
                keeper.change_map(town_name)
                return keeper
            except Exception as e:
                print(f'[{town_name}] CARLA rebuild {i + 1}/{max_retries} failed: {e}')
                cls._force_kill_container(container_name)
                time.sleep(5)
        return None
if __name__ == '__main__':
    carla_keeper = CARLAKeeper(0.05, '0.9.16')
    carla_keeper.change_map('Town01')
