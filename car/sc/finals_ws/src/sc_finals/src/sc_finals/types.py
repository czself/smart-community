"""Data types shared by the finals mission (Python 3.8, no ROS).

Poses are (x, y, yaw) in the map frame (metres, radians); boxes are (x1, y1, x2, y2)
image pixels with x2, y2 exclusive. The mission drives through route points: a
`station` is where the robot stops and runs tasks, a `light` is the waiting pose
in front of a stop line, a `via` is only passed through and a `park` point ends a
route. A task looks at the frames taken at one station and returns a Result whose
`facts` sentences.py turns into the official terminal line and whose `marks` are
drawn on the evidence image.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

Pose = Tuple[float, float, float]
Box = Tuple[int, int, int, int]

# task names allowed in mission.yaml (traffic lights and parking are point kinds, not tasks)
TASKS = ('people', 'garbage', 'fire', 'plate', 'thermal', 'gauge', 'meter', 'bikes', 'noentry')
KINDS = ('station', 'light', 'via', 'park')


@dataclass
class Point:
    name: str
    kind: str                                               # one of KINDS
    pose: Pose
    tasks: List[str] = field(default_factory=list)          # stations only, run in this order
    params: Dict[str, Any] = field(default_factory=dict)    # e.g. {'street': 'A'}, {'slot': 1}
    work_s: float = 0.0     # longest stay: observing (station), waiting reserve (light), manoeuvre (park)
    value: float = 0.0      # points at stake, used to choose what to skip when time is short
    required: bool = False  # never skipped: lights, park points, the branch point


@dataclass
class Branch:
    # The referee puts the no-entry sign at one of two places (rules p8); it must be seen before the junction
    # (training 2026-11-09). The branch point looks its own way first, then turns to params yaw_2.
    point: str      # station whose noentry looks choose the route (last point of Mission.main)
    present: str    # route taken when the sign stands at the first place (seen looking the point's way)
    absent: str     # route taken when it stands at the second place (seen after turning to yaw_2)
    unseen: str = ''    # route taken when neither place showed it (plan.py: absent unless set)


@dataclass
class Mission:
    start: Pose
    points: Dict[str, Point]
    main: List[str]                     # from the start up to the branch point (or to the park point)
    routes: Dict[str, List[str]]        # after the branch point, each ending at a park point
    branch: Optional[Branch] = None
    limit_s: float = 300.0              # one round
    margin_s: float = 15.0              # safety margin before the limit
    speed_mps: float = 0.2              # planning speed for travel estimates
    path_factor: float = 1.3            # path length / straight distance
    skip: bool = True                   # optional stations may be skipped when the budget says the rest will not fit
    # via points passed through (nav: pass_xy_m, pass_yaw_rad; 0 = off): the next goal is sent as soon as the car is
    # this near the via's pose, so the base does not stop and start again there (a via with params stop: true does)
    pass_xy_m: float = 0.0
    pass_yaw_rad: float = 0.0


@dataclass
class Frame:
    image: Any                          # BGR uint8 image (thermal: float32 deg C array)
    stamp: float                        # mission clock, s
    source: str = 'color'               # 'color' | 'thermal'
    meta: Dict[str, Any] = field(default_factory=dict)   # the fake backend puts ground truth here


@dataclass
class Mark:
    box: Box
    label: str
    colour: str = 'other'               # key of annotate.COLOURS or an RGB tuple
    polygon: Optional[List[Tuple[int, int]]] = None      # e.g. a gauge needle


@dataclass
class Result:
    task: str
    point: str
    facts: Dict[str, Any] = field(default_factory=dict)
    marks: List[Mark] = field(default_factory=list)
    frame: Optional[Frame] = None
    error: str = ''
    agree: Optional[float] = None       # share of the frames that gave this answer (confirm.py); None = not known
