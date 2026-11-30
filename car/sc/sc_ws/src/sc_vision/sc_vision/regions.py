"""Patrol stations and the ground regions of their figure groups (field frame = map frame).

Block outlines come from the official ground picture (HANDOFF section 5):
block A is an inverted L (top bar x -1.405..0.804, y 0.792..1.405; vertical bar
x 0.187..0.804), block B is x -1.409..-0.389, y -1.413..0.204 (figures in the
upper cell, y > -0.51). A station looks at the figures standing along one block
edge, facing the road the robot is on, so its region is a strip along that edge:
from `out` metres outside the edge to `depth` metres inside, over the edge span.

Corners: a point inside two strips belongs to the strip whose edge is nearer, so
the strips partition the ground and every figure has exactly one owner station.
A figure seen from two stations (block corners) therefore lands in the same
region from both views and is counted once (see fusion.PeopleTracker as well).
Only block geometry is used here, never the figure positions of sc_sim.layout.
"""

STATIONS = {
    # name: block, Chinese label, edge axis/value, inward sign, span axis/range
    'A_north': dict(block='A', label='A街北排', axis='y', edge=1.405, inward=-1, span=(-1.405, 0.804)),
    'A_west': dict(block='A', label='A街西列', axis='x', edge=-1.405, inward=+1, span=(0.792, 1.405)),
    'A_south': dict(block='A', label='A街南排', axis='y', edge=0.792, inward=+1, span=(-1.405, 0.187)),
    'B_north': dict(block='B', label='B街北排', axis='y', edge=0.204, inward=-1, span=(-1.409, -0.389)),
    'B_east': dict(block='B', label='B街东列', axis='x', edge=-0.389, inward=-1, span=(-0.51, 0.204)),
}
BLOCK_LABEL = {'A': 'A街', 'B': 'B街'}
CAR_SLOTS = (1, 2, 3)
LIGHT_LABEL = {'upper': '上路口', 'lower': '下路口'}

DEPTH = 0.30   # strip depth into the block (figures stand ~0.15 m inside)
OUT = 0.06     # tolerance outside the block edge (projection / localisation error)
SPAN_TOL = 0.05


def depth_in(station, x, y):
    """Signed distance inside the block from the station's edge, or None when outside the strip."""
    s = STATIONS[station]
    along, across = (x, y) if s['axis'] == 'y' else (y, x)
    d = s['inward'] * (across - s['edge'])
    lo, hi = s['span']
    if not (lo - SPAN_TOL <= along <= hi + SPAN_TOL) or not (-OUT <= d <= DEPTH):
        return None
    return d


def owner(x, y):
    """Station whose strip owns the ground point (nearest edge wins), or None."""
    best = None
    for name in STATIONS:
        d = depth_in(name, x, y)
        if d is not None and (best is None or d < best[1]):
            best = (name, d)
    return best[0] if best else None


def base_station(station):
    """'B_north_2' (a second stop for the same row) -> 'B_north'; unknown names unchanged."""
    for name in STATIONS:
        if station == name or station.startswith(name + '_'):
            return name
    return station


def station_label(station):
    return STATIONS[station]['label'] if station in STATIONS else str(station)


def block_of(station):
    return STATIONS[station]['block'] if station in STATIONS else None
