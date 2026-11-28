from __future__ import annotations
import math
import numpy as np

class RouteProgress:

    def __init__(self, points, position):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if len(points) > 1:
            points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-06]]
        self.points = points
        self.position = np.asarray(position, dtype=float)
        self.travelled_m = 0.0
        self.arc_m = 0.0
        self.initial_arc_m = 0.0
        self.lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        self.cumulative = np.r_[0.0, np.cumsum(self.lengths)]
        if len(self.lengths):
            self.arc_m = self._project(self.position, 0.0, float(self.cumulative[-1]))
            self.initial_arc_m = self.arc_m

    def _project(self, position, low, high):
        starts = self.points[:-1]
        segments = np.diff(self.points, axis=0)
        fractions = np.clip(np.sum((position - starts) * segments, axis=1) / self.lengths ** 2, 0, 1)
        arcs = self.cumulative[:-1] + fractions * self.lengths
        arcs = np.clip(arcs, low, high)
        fractions = np.clip((arcs - self.cumulative[:-1]) / self.lengths, 0, 1)
        projections = starts + fractions[:, None] * segments
        valid = (self.cumulative[1:] >= low) & (self.cumulative[:-1] <= high)
        distances = np.sum((projections - position) ** 2, axis=1)
        distances[~valid] = np.inf
        return float(arcs[int(np.argmin(distances))])

    def update(self, position):
        position = np.asarray(position, dtype=float)
        displacement = float(np.linalg.norm(position - self.position))
        self.travelled_m += displacement
        self.position = position
        if len(self.lengths):
            high = min(float(self.cumulative[-1]), self.arc_m + displacement + 2.0)
            self.arc_m = max(self.arc_m, self._project(position, self.arc_m, high))
        return self.fraction

    @property
    def completed_m(self):
        return self.arc_m - self.initial_arc_m

    @property
    def remaining_m(self):
        return float(self.cumulative[-1]) - self.arc_m if len(self.lengths) else None

    @property
    def fraction(self):
        length = float(self.cumulative[-1]) - self.initial_arc_m
        return min(1.0, self.completed_m / length) if length > 1e-06 else None

def actor_footprint(actor):
    try:
        box = actor.bounding_box
        transform = actor.get_transform()
        (ex, ey) = (float(box.extent.x), float(box.extent.y))
        if ex <= 0 or ey <= 0:
            return None
        yaw = math.radians(float(transform.rotation.yaw))
        box_yaw = math.radians(float(getattr(box.rotation, 'yaw', 0.0)))
        (c, s) = (math.cos(yaw), math.sin(yaw))
        center = np.array([transform.location.x + c * box.location.x - s * box.location.y, transform.location.y + s * box.location.x + c * box.location.y])
        (c, s) = (math.cos(yaw + box_yaw), math.sin(yaw + box_yaw))
        corners = np.array([[ex, ey], [-ex, ey], [-ex, -ey], [ex, -ey]])
        return corners @ np.array([[c, s], [-s, c]]) + center
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None

def footprint_distance(first, second):
    for polygon in (first, second):
        edges = np.roll(polygon, -1, axis=0) - polygon
        axes = np.column_stack((-edges[:, 1], edges[:, 0]))[:2]
        for axis in axes:
            (a, b) = (first @ axis, second @ axis)
            if a.max() < b.min() or b.max() < a.min():
                break
        else:
            continue
        break
    else:
        return 0.0
    minimum = float('inf')
    for (vertices, polygon) in ((first, second), (second, first)):
        starts = polygon
        edges = np.roll(polygon, -1, axis=0) - starts
        delta = vertices[:, None, :] - starts[None, :, :]
        fractions = np.clip(np.sum(delta * edges, axis=-1) / np.sum(edges ** 2, axis=-1), 0, 1)
        distances = np.linalg.norm(delta - fractions[..., None] * edges, axis=-1)
        minimum = min(minimum, float(distances.min()))
    return minimum

def initial_actor_issues(actor):
    issues = []
    try:
        transform = actor.get_transform()
        velocity = actor.get_velocity()
        values = [transform.location.x, transform.location.y, transform.location.z, transform.rotation.pitch, transform.rotation.roll, velocity.x, velocity.y, velocity.z]
        if not all((math.isfinite(float(value)) for value in values)):
            issues.append('non_finite_state')
        roll = (float(transform.rotation.roll) + 180) % 360 - 180
        pitch = (float(transform.rotation.pitch) + 180) % 360 - 180
        if abs(roll) > 30 or abs(pitch) > 30:
            issues.append('tilted_vehicle')
        if abs(velocity.z) > 0.5:
            issues.append('unsettled_vehicle')
    except (AttributeError, RuntimeError, TypeError, ValueError):
        issues.append('actor_state_unavailable')
    return issues
