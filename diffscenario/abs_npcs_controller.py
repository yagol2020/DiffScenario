from __future__ import annotations
import heapq
import math
from typing import Dict, List, Optional, Set, Tuple
import carla
import numpy as np

class ABSNPCsController:

    def __init__(self):
        self.npc_agents = None
        self._carla_map = None

    def load_npcs(self, npc_agents):
        self.npc_agents = npc_agents

    def reset(self) -> None:
        raise NotImplementedError

    def update(self, ego, **kwargs) -> Set[int]:
        raise NotImplementedError

    def get_npcs_vehicles_future_trajs(self) -> Dict[int, dict]:
        raise NotImplementedError

    def control_one_step(self, npc_idx: int):
        raise NotImplementedError

    def has_active_trajectory(self) -> bool:
        return bool(getattr(self, '_controlled_idxs', set()) and getattr(self, '_traj_cache', {}))

    def _active_trajectories_complete(self, completion_distance: float) -> bool:
        return all((self._trajectory_complete(npc_idx, completion_distance) for npc_idx in getattr(self, '_controlled_idxs', set())))

    def _trajectory_complete(self, npc_idx: int, completion_distance: float) -> bool:
        cache = getattr(self, '_traj_cache', {}).get(npc_idx)
        if cache is None:
            return True
        waypoints = np.asarray(cache.get('waypoints', []), dtype=np.float32)
        if waypoints.size == 0:
            return True
        waypoints = waypoints.reshape(-1, 2)
        loc = self.npc_agents[npc_idx][0].get_location()
        dists = np.hypot(waypoints[:, 0] - loc.x, waypoints[:, 1] - loc.y)
        return bool(np.argmin(dists) == len(waypoints) - 1 or dists[-1] <= completion_distance)

    def _select_target_npcs(self, ego: carla.Vehicle, k: int) -> list:
        if not self.npc_agents:
            return []
        carla_map = self._get_carla_map(ego)
        if carla_map is None:
            return self._select_target_npcs_straight(ego, k)
        ego_wp = carla_map.get_waypoint(ego.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
        if ego_wp is None:
            return self._select_target_npcs_straight(ego, k)
        ego_loc = ego.get_location()
        npc_targets: Dict[int, Tuple[int, int, float, float]] = {}
        straight_dist: Dict[int, float] = {}
        for npc_idx in self.npc_agents:
            npc = self.npc_agents[npc_idx][0]
            npc_loc = npc.get_location()
            straight_dist[npc_idx] = ego_loc.distance(npc_loc)
            npc_wp = carla_map.get_waypoint(npc_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            if npc_wp is not None:
                npc_targets[npc_idx] = (npc_wp.road_id, npc_wp.lane_id, npc_wp.s, straight_dist[npc_idx])
        route_dist = self._route_distances(ego_wp, npc_targets)
        reachable = sorted(route_dist, key=route_dist.get)
        unreachable = sorted((i for i in self.npc_agents if i not in route_dist), key=lambda i: straight_dist.get(i, float('inf')))
        return (reachable + unreachable)[:k]

    def _select_target_npcs_straight(self, ego: carla.Vehicle, k: int) -> list:
        ego_loc = ego.get_location()
        dist_to_ego_map = {}
        for npc_idx in self.npc_agents.keys():
            npc = self.npc_agents[npc_idx][0]
            dist_to_ego_map[npc_idx] = ego_loc.distance(npc.get_location())
        return sorted(dist_to_ego_map, key=dist_to_ego_map.get)[:k]

    def _get_carla_map(self, ego):
        if self._carla_map is None:
            try:
                self._carla_map = ego.get_world().get_map()
            except Exception:
                self._carla_map = None
        return self._carla_map
    _ROUTE_SEARCH_RADIUS = 80.0
    _ROUTE_STEP = 2.0
    _ROUTE_LANE_CHANGE_COST = 4.0

    def _route_distances(self, ego_wp: carla.Waypoint, npc_targets: Dict[int, Tuple[int, int, float, float]]) -> Dict[int, float]:
        max_dist = getattr(self, '_route_search_radius', self._ROUTE_SEARCH_RADIUS)
        step = getattr(self, '_route_step', self._ROUTE_STEP)
        lane_change_cost = getattr(self, '_route_lane_change_cost', self._ROUTE_LANE_CHANGE_COST)
        pending: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
        for (idx, (rid, lid, s, _straight)) in npc_targets.items():
            pending.setdefault((rid, lid), []).append((idx, s))
        if not pending:
            return {}
        result: Dict[int, float] = {}
        visited: Dict[Tuple[int, int, int, int], float] = {}
        counter = 0
        heap: List[Tuple[float, int, carla.Waypoint]] = [(0.0, counter, ego_wp)]
        while heap:
            (d, _, wp) = heapq.heappop(heap)
            if d > max_dist:
                break
            node_key = (wp.road_id, wp.section_id, wp.lane_id, int(round(wp.s / step)))
            prev = visited.get(node_key)
            if prev is not None and prev <= d:
                continue
            visited[node_key] = d
            lane_key = (wp.road_id, wp.lane_id)
            hit = pending.get(lane_key)
            if hit:
                for (idx, npc_s) in hit:
                    cand = d + abs(wp.s - npc_s)
                    if cand <= max_dist and (idx not in result or cand < result[idx]):
                        result[idx] = cand
            for (nb, cost) in self._lane_neighbors(wp, step, lane_change_cost):
                nd = d + cost
                if nd <= max_dist:
                    counter += 1
                    heapq.heappush(heap, (nd, counter, nb))
        return result

    @staticmethod
    def _lane_neighbors(wp: carla.Waypoint, step: float, lane_change_cost: float) -> List[Tuple[carla.Waypoint, float]]:
        out: List[Tuple[carla.Waypoint, float]] = []
        try:
            for nx in wp.next(step):
                out.append((nx, step))
        except RuntimeError:
            pass
        try:
            for pv in wp.previous(step):
                out.append((pv, step))
        except RuntimeError:
            pass
        for getter in (wp.get_left_lane, wp.get_right_lane):
            try:
                nb = getter()
            except RuntimeError:
                nb = None
            if nb is not None and nb.lane_type == carla.LaneType.Driving:
                out.append((nb, lane_change_cost))
        return out

    @staticmethod
    def _actor_to_world_state(actor) -> tuple:
        from diffscenario._geometry import carla_state_to_world
        tf = actor.get_transform()
        vel = actor.get_velocity()
        speed = math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
        return carla_state_to_world(tf.location.x, tf.location.y, tf.rotation.yaw, speed)

    @staticmethod
    def _fit_to_k(agent_hist: np.ndarray, agent_mask: np.ndarray, K: int):
        n = agent_hist.shape[0]
        if n == K:
            return (agent_hist, agent_mask)
        if n > K:
            return (agent_hist[:K], agent_mask[:K])
        pad_h = np.zeros((K - n, *agent_hist.shape[1:]), dtype=agent_hist.dtype)
        pad_m = np.zeros((K - n,), dtype=agent_mask.dtype)
        return (np.concatenate([agent_hist, pad_h], axis=0), np.concatenate([agent_mask, pad_m], axis=0))

    def _generate_npcs_traj(self, ego) -> None:
        raise NotImplementedError
