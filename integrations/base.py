from simulation.carla_keeper import CARLAKeeper

class AbsADSRunner:

    def __init__(self, config, carla_keeper: CARLAKeeper, inside_control_flag: bool):
        self.config = config
        self.carla_keeper = carla_keeper
        self.inside_control_flag = inside_control_flag

    def initialize(self, ego, ego_sp, ego_dp):
        raise NotImplementedError('Subclasses must implement this method')

    def process_each_step(self):
        raise NotImplementedError('Subclasses must implement this method')

    def run_control(self):
        raise NotImplementedError('Subclasses must implement this method')

    def get_ego_route(self):
        return None

    def save_video(self, video_save_path):
        raise NotImplementedError('Subclasses must implement this method')

    def cleanup(self):
        raise NotImplementedError('Subclasses must implement this method')
