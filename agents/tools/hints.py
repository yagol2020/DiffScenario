import sys
if sys.version_info < (3, 6):
    from collections import namedtuple
    ObstacleDetectionResult = namedtuple('ObstacleDetectionResult', ['obstacle_was_found', 'obstacle', 'distance'])
    TrafficLightDetectionResult = namedtuple('TrafficLightDetectionResult', ['traffic_light_was_found', 'traffic_light'])
else:
    from typing import NamedTuple, Union, TYPE_CHECKING
    from carla import Actor, TrafficLight
    '\n    # Python 3.6+, incompatible with Python 2.7 syntax\n    class ObstacleDetectionResult(NamedTuple):\n        obstacle_was_found : bool\n        obstacle : Union[Actor, None]\n        distance : float\n        # distance : Union[float, Literal[-1]] # Python 3.8+ only\n\n    class TrafficLightDetectionResult(NamedTuple):\n        traffic_light_was_found : bool\n        traffic_light : Union[TrafficLight, None]\n    '
    if TYPE_CHECKING:
        from typing import Literal
        ObstacleDetectionResult = NamedTuple('ObstacleDetectionResult', [('obstacle_was_found', bool), ('obstacle', Union[Actor, None]), ('distance', Union[float, Literal[-1]])])
    else:
        ObstacleDetectionResult = NamedTuple('ObstacleDetectionResult', [('obstacle_was_found', bool), ('obstacle', Union[Actor, None]), ('distance', float)])
    TrafficLightDetectionResult = NamedTuple('TrafficLightDetectionResult', [('traffic_light_was_found', bool), ('traffic_light', Union[TrafficLight, None])])
