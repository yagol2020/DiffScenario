from __future__ import annotations
from collections import deque
from typing import Dict, List, Optional
import numpy as np
from diffscenario._geometry import world_to_ego_centric

class HistoryBuffer:

    def __init__(self, past_steps: int=20, tick_stride: int=2, feature_dim: int=4):
        self.past_steps = past_steps
        self.history_len = past_steps + 1
        self.tick_stride = tick_stride
        self.feature_dim = feature_dim
        self._frames: deque = deque(maxlen=self.history_len)

    def reset(self) -> None:
        self._frames.clear()

    def record(self, ego_state: tuple, npc_states: Dict[int, tuple]) -> None:
        self._frames.append({'ego': ego_state, 'npcs': dict(npc_states)})

    @property
    def num_frames(self) -> int:
        return len(self._frames)

    def is_warm(self) -> bool:
        return len(self._frames) >= self.history_len

    def _anchor(self) -> tuple:
        latest = self._frames[-1]['ego']
        return (latest[0], latest[1], latest[2])

    def build_ego_history(self) -> np.ndarray:
        (ego_x, ego_y, ego_h) = self._anchor()
        frames = self._padded_frames()
        out = np.zeros((self.feature_dim, self.history_len), dtype=np.float32)
        for (t, frame) in enumerate(frames):
            (wx, wy, wh, v) = frame['ego']
            (lx, ly, lh) = world_to_ego_centric(wx, wy, wh, ego_x, ego_y, ego_h)
            out[:, t] = [lx, ly, lh, v]
        return out

    def build_agent_history(self, npc_ids: List[int]) -> tuple:
        (ego_x, ego_y, ego_h) = self._anchor()
        frames = self._padded_frames()
        K = len(npc_ids)
        agent_history = np.zeros((K, self.feature_dim, self.history_len), dtype=np.float32)
        agent_mask = np.zeros((K,), dtype=bool)
        for (k, npc_id) in enumerate(npc_ids):
            for (t, frame) in enumerate(frames):
                state = frame['npcs'].get(npc_id)
                if state is None:
                    continue
                (wx, wy, wh, v) = state
                (lx, ly, lh) = world_to_ego_centric(wx, wy, wh, ego_x, ego_y, ego_h)
                agent_history[k, :, t] = [lx, ly, lh, v]
            if self._frames[-1]['npcs'].get(npc_id) is not None:
                agent_mask[k] = True
        return (agent_history, agent_mask)

    def latest_ego_world_pose(self) -> Optional[tuple]:
        if not self._frames:
            return None
        return self._anchor()

    def _padded_frames(self) -> List[dict]:
        frames = list(self._frames)
        if len(frames) < self.history_len and frames:
            pad = [frames[0]] * (self.history_len - len(frames))
            frames = pad + frames
        return frames
