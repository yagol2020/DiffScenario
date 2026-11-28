import carla
from shapely.geometry import Polygon
from agents.navigation.local_planner import LocalPlanner, RoadOption
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.tools.misc import get_speed, is_within_distance, get_trafficlight_trigger_location
from agents.tools.hints import ObstacleDetectionResult, TrafficLightDetectionResult

class BasicAgent:

    def __init__(self, vehicle, target_speed=20, opt_dict={}, map_inst=None, grp_inst=None):
        self._vehicle = vehicle
        self._world = self._vehicle.get_world()
        if map_inst:
            if isinstance(map_inst, carla.Map):
                self._map = map_inst
            else:
                print("Warning: Ignoring the given map as it is not a 'carla.Map'")
                self._map = self._world.get_map()
        else:
            self._map = self._world.get_map()
        self._last_traffic_light = None
        self._ignore_traffic_lights = False
        self._ignore_stop_signs = False
        self._ignore_vehicles = False
        self._use_bbs_detection = False
        self._target_speed = target_speed
        self._sampling_resolution = 2.0
        self._base_tlight_threshold = 5.0
        self._base_vehicle_threshold = 5.0
        self._speed_ratio = 1
        self._max_brake = 0.5
        self._offset = 0
        opt_dict['target_speed'] = target_speed
        if 'ignore_traffic_lights' in opt_dict:
            self._ignore_traffic_lights = opt_dict['ignore_traffic_lights']
        if 'ignore_stop_signs' in opt_dict:
            self._ignore_stop_signs = opt_dict['ignore_stop_signs']
        if 'ignore_vehicles' in opt_dict:
            self._ignore_vehicles = opt_dict['ignore_vehicles']
        if 'use_bbs_detection' in opt_dict:
            self._use_bbs_detection = opt_dict['use_bbs_detection']
        if 'sampling_resolution' in opt_dict:
            self._sampling_resolution = opt_dict['sampling_resolution']
        if 'base_tlight_threshold' in opt_dict:
            self._base_tlight_threshold = opt_dict['base_tlight_threshold']
        if 'base_vehicle_threshold' in opt_dict:
            self._base_vehicle_threshold = opt_dict['base_vehicle_threshold']
        if 'detection_speed_ratio' in opt_dict:
            self._speed_ratio = opt_dict['detection_speed_ratio']
        if 'max_brake' in opt_dict:
            self._max_brake = opt_dict['max_brake']
        if 'offset' in opt_dict:
            self._offset = opt_dict['offset']
        self._local_planner = LocalPlanner(self._vehicle, opt_dict=opt_dict, map_inst=self._map)
        if grp_inst:
            if isinstance(grp_inst, GlobalRoutePlanner):
                self._global_planner = grp_inst
            else:
                print("Warning: Ignoring the given map as it is not a 'carla.Map'")
                self._global_planner = GlobalRoutePlanner(self._map, self._sampling_resolution)
        else:
            self._global_planner = GlobalRoutePlanner(self._map, self._sampling_resolution)
        self._lights_list = self._world.get_actors().filter('*traffic_light*')
        self._lights_map = {}

    def add_emergency_stop(self, control):
        control.throttle = 0.0
        control.brake = self._max_brake
        control.hand_brake = False
        return control

    def set_target_speed(self, speed):
        self._target_speed = speed
        self._local_planner.set_speed(speed)

    def follow_speed_limits(self, value=True):
        self._local_planner.follow_speed_limits(value)

    def get_local_planner(self):
        return self._local_planner

    def get_global_planner(self):
        return self._global_planner

    def set_destination(self, end_location, start_location=None, clean_queue=True):
        if not start_location:
            if clean_queue and self._local_planner.target_waypoint:
                start_location = self._local_planner.target_waypoint.transform.location
            elif not clean_queue and self._local_planner._waypoints_queue:
                start_location = self._local_planner._waypoints_queue[-1][0].transform.location
            else:
                start_location = self._vehicle.get_location()
        start_waypoint = self._map.get_waypoint(start_location)
        end_waypoint = self._map.get_waypoint(end_location)
        route_trace = self.trace_route(start_waypoint, end_waypoint)
        self._local_planner.set_global_plan(route_trace, clean_queue=clean_queue)

    def set_global_plan(self, plan, stop_waypoint_creation=True, clean_queue=True):
        self._local_planner.set_global_plan(plan, stop_waypoint_creation=stop_waypoint_creation, clean_queue=clean_queue)

    def trace_route(self, start_waypoint, end_waypoint):
        start_location = start_waypoint.transform.location
        end_location = end_waypoint.transform.location
        return self._global_planner.trace_route(start_location, end_location)

    def run_step(self):
        hazard_detected = False
        vehicle_list = self._world.get_actors().filter('*vehicle*')
        vehicle_speed = get_speed(self._vehicle) / 3.6
        max_vehicle_distance = self._base_vehicle_threshold + self._speed_ratio * vehicle_speed
        (affected_by_vehicle, _, _) = self._vehicle_obstacle_detected(vehicle_list, max_vehicle_distance)
        if affected_by_vehicle:
            hazard_detected = True
        max_tlight_distance = self._base_tlight_threshold + self._speed_ratio * vehicle_speed
        (affected_by_tlight, _) = self._affected_by_traffic_light(self._lights_list, max_tlight_distance)
        if affected_by_tlight:
            hazard_detected = True
        control = self._local_planner.run_step()
        if hazard_detected:
            control = self.add_emergency_stop(control)
        return control

    def done(self):
        return self._local_planner.done()

    def ignore_traffic_lights(self, active=True):
        self._ignore_traffic_lights = active

    def ignore_stop_signs(self, active=True):
        self._ignore_stop_signs = active

    def ignore_vehicles(self, active=True):
        self._ignore_vehicles = active

    def set_offset(self, offset):
        self._local_planner.set_offset(offset)

    def lane_change(self, direction, same_lane_time=0, other_lane_time=0, lane_change_time=2):
        speed = self._vehicle.get_velocity().length()
        path = self._generate_lane_change_path(self._map.get_waypoint(self._vehicle.get_location()), direction, same_lane_time * speed, other_lane_time * speed, lane_change_time * speed, False, 1, self._sampling_resolution)
        if not path:
            print('WARNING: Ignoring the lane change as no path was found')
        self.set_global_plan(path)

    def _affected_by_traffic_light(self, lights_list=None, max_distance=None):
        if self._ignore_traffic_lights:
            return TrafficLightDetectionResult(False, None)
        if not lights_list:
            lights_list = self._world.get_actors().filter('*traffic_light*')
        if not max_distance:
            max_distance = self._base_tlight_threshold
        if self._last_traffic_light:
            if self._last_traffic_light.state != carla.TrafficLightState.Red:
                self._last_traffic_light = None
            else:
                return TrafficLightDetectionResult(True, self._last_traffic_light)
        ego_vehicle_location = self._vehicle.get_location()
        ego_vehicle_waypoint = self._map.get_waypoint(ego_vehicle_location)
        for traffic_light in lights_list:
            if traffic_light.id in self._lights_map:
                trigger_wp = self._lights_map[traffic_light.id]
            else:
                trigger_location = get_trafficlight_trigger_location(traffic_light)
                trigger_wp = self._map.get_waypoint(trigger_location)
                self._lights_map[traffic_light.id] = trigger_wp
            if trigger_wp.transform.location.distance(ego_vehicle_location) > max_distance:
                continue
            if trigger_wp.road_id != ego_vehicle_waypoint.road_id:
                continue
            ve_dir = ego_vehicle_waypoint.transform.get_forward_vector()
            wp_dir = trigger_wp.transform.get_forward_vector()
            dot_ve_wp = ve_dir.x * wp_dir.x + ve_dir.y * wp_dir.y + ve_dir.z * wp_dir.z
            if dot_ve_wp < 0:
                continue
            if traffic_light.state != carla.TrafficLightState.Red:
                continue
            if is_within_distance(trigger_wp.transform, self._vehicle.get_transform(), max_distance, [0, 90]):
                self._last_traffic_light = traffic_light
                return TrafficLightDetectionResult(True, traffic_light)
        return TrafficLightDetectionResult(False, None)

    def _vehicle_obstacle_detected(self, vehicle_list=None, max_distance=None, up_angle_th=90, low_angle_th=0, lane_offset=0):

        def get_route_polygon():
            route_bb = []
            extent_y = self._vehicle.bounding_box.extent.y
            r_ext = extent_y + self._offset
            l_ext = -extent_y + self._offset
            r_vec = ego_transform.get_right_vector()
            p1 = ego_location + carla.Location(r_ext * r_vec.x, r_ext * r_vec.y)
            p2 = ego_location + carla.Location(l_ext * r_vec.x, l_ext * r_vec.y)
            route_bb.extend([[p1.x, p1.y, p1.z], [p2.x, p2.y, p2.z]])
            for (wp, _) in self._local_planner.get_plan():
                if ego_location.distance(wp.transform.location) > max_distance:
                    break
                r_vec = wp.transform.get_right_vector()
                p1 = wp.transform.location + carla.Location(r_ext * r_vec.x, r_ext * r_vec.y)
                p2 = wp.transform.location + carla.Location(l_ext * r_vec.x, l_ext * r_vec.y)
                route_bb.extend([[p1.x, p1.y, p1.z], [p2.x, p2.y, p2.z]])
            if len(route_bb) < 3:
                return None
            return Polygon(route_bb)
        if self._ignore_vehicles:
            return ObstacleDetectionResult(False, None, -1)
        if vehicle_list is None:
            vehicle_list = self._world.get_actors().filter('*vehicle*')
        if len(vehicle_list) == 0:
            return ObstacleDetectionResult(False, None, -1)
        if not max_distance:
            max_distance = self._base_vehicle_threshold
        ego_transform = self._vehicle.get_transform()
        ego_location = ego_transform.location
        ego_wpt = self._map.get_waypoint(ego_location)
        if ego_wpt.lane_id < 0 and lane_offset != 0:
            lane_offset *= -1
        ego_front_transform = ego_transform
        ego_front_transform.location += carla.Location(self._vehicle.bounding_box.extent.x * ego_transform.get_forward_vector())
        opposite_invasion = abs(self._offset) + self._vehicle.bounding_box.extent.y > ego_wpt.lane_width / 2
        use_bbs = self._use_bbs_detection or opposite_invasion or ego_wpt.is_junction
        route_polygon = get_route_polygon()
        for target_vehicle in vehicle_list:
            if target_vehicle.id == self._vehicle.id:
                continue
            target_transform = target_vehicle.get_transform()
            if target_transform.location.distance(ego_location) > max_distance:
                continue
            target_wpt = self._map.get_waypoint(target_transform.location, lane_type=carla.LaneType.Any)
            if (use_bbs or target_wpt.is_junction) and route_polygon:
                target_bb = target_vehicle.bounding_box
                target_vertices = target_bb.get_world_vertices(target_vehicle.get_transform())
                target_list = [[v.x, v.y, v.z] for v in target_vertices]
                target_polygon = Polygon(target_list)
                if route_polygon.intersects(target_polygon):
                    return ObstacleDetectionResult(True, target_vehicle, target_vehicle.get_location().distance(ego_location))
            else:
                if target_wpt.road_id != ego_wpt.road_id or target_wpt.lane_id != ego_wpt.lane_id + lane_offset:
                    next_wpt = self._local_planner.get_incoming_waypoint_and_direction(steps=3)[0]
                    if not next_wpt:
                        continue
                    if target_wpt.road_id != next_wpt.road_id or target_wpt.lane_id != next_wpt.lane_id + lane_offset:
                        continue
                target_forward_vector = target_transform.get_forward_vector()
                target_extent = target_vehicle.bounding_box.extent.x
                target_rear_transform = target_transform
                target_rear_transform.location -= carla.Location(x=target_extent * target_forward_vector.x, y=target_extent * target_forward_vector.y)
                if is_within_distance(target_rear_transform, ego_front_transform, max_distance, [low_angle_th, up_angle_th]):
                    return ObstacleDetectionResult(True, target_vehicle, target_transform.location.distance(ego_transform.location))
        return ObstacleDetectionResult(False, None, -1)

    @staticmethod
    def _generate_lane_change_path(waypoint, direction='left', distance_same_lane=10, distance_other_lane=25, lane_change_distance=25, check=True, lane_changes=1, step_distance=2):
        distance_same_lane = max(distance_same_lane, 0.1)
        distance_other_lane = max(distance_other_lane, 0.1)
        lane_change_distance = max(lane_change_distance, 0.1)
        plan = []
        plan.append((waypoint, RoadOption.LANEFOLLOW))
        option = RoadOption.LANEFOLLOW
        distance = 0
        while distance < distance_same_lane:
            next_wps = plan[-1][0].next(step_distance)
            if not next_wps:
                return []
            next_wp = next_wps[0]
            distance += next_wp.transform.location.distance(plan[-1][0].transform.location)
            plan.append((next_wp, RoadOption.LANEFOLLOW))
        if direction == 'left':
            option = RoadOption.CHANGELANELEFT
        elif direction == 'right':
            option = RoadOption.CHANGELANERIGHT
        else:
            return []
        lane_changes_done = 0
        lane_change_distance = lane_change_distance / lane_changes
        while lane_changes_done < lane_changes:
            next_wps = plan[-1][0].next(lane_change_distance)
            if not next_wps:
                return []
            next_wp = next_wps[0]
            if direction == 'left':
                if check and str(next_wp.lane_change) not in ['Left', 'Both']:
                    return []
                side_wp = next_wp.get_left_lane()
            else:
                if check and str(next_wp.lane_change) not in ['Right', 'Both']:
                    return []
                side_wp = next_wp.get_right_lane()
            if not side_wp or side_wp.lane_type != carla.LaneType.Driving:
                return []
            plan.append((side_wp, option))
            lane_changes_done += 1
        distance = 0
        while distance < distance_other_lane:
            next_wps = plan[-1][0].next(step_distance)
            if not next_wps:
                return []
            next_wp = next_wps[0]
            distance += next_wp.transform.location.distance(plan[-1][0].transform.location)
            plan.append((next_wp, RoadOption.LANEFOLLOW))
        return plan
