"""Read and validate finals mission configurations."""
import copy
import json
import os

from sc_finals.types import Mission, Point, Branch, TASKS, KINDS

CAMERAS = ("dabai", "mono")     # params camera: where a station's colour pictures come from (default dabai)
EXPOSURE_MAX = 5000             # params exposure: the Dabai's exposure_time_absolute, 1-5000 (backends/color_exposure)
# params nav: DWAPlannerROS parameters for the goal to this point (mission.Runner.point_nav) and their ranges
NAV_KEYS = {"max_vel_x": (0.0, 1.0), "min_vel_x": (-1.0, 1.0), "max_vel_theta": (0.0, 5.0),
            "min_vel_theta": (0.0, 5.0), "acc_lim_x": (0.0, 10.0), "acc_lim_theta": (0.0, 20.0),
            "xy_goal_tolerance": (0.0, 0.5), "yaw_goal_tolerance": (0.0, 3.2), "sim_time": (0.1, 5.0),
            "path_distance_bias": (0.0, 200.0), "goal_distance_bias": (0.0, 200.0), "occdist_scale": (0.0, 10.0),
            "twirling_scale": (0.0, 100.0), "forward_point_distance": (0.0, 1.0)}


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError("{} must be a dict".format(label))
    return value


def _keys(value, allowed, label):
    _mapping(value, label)
    for key in value:
        if key not in allowed:
            raise ValueError("{}: unknown key {!r}".format(label, key))


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("{} must be a number".format(label))
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError("{} must be a number".format(label)) from exc
    return result


def _pose(value, label):
    message = "{} must be [x, y, yaw]".format(label)
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(message)
    try:
        return tuple(_number(item, label) for item in value)
    except ValueError as exc:
        raise ValueError(message) from exc


def _names(value, points, label):
    if not isinstance(value, list) or not value:
        raise ValueError("{} must be a nonempty list".format(label))
    for name in value:
        if not isinstance(name, str) or name not in points:
            raise ValueError("{}: unknown point {!r}".format(label, name))
    return list(value)


def _sign_params(point):
    """The branch point's look at the second place of the sign: params yaw_2 (radians), ahead_x_2 (the lane there,
    fractions of the width), sign_tries (rounds of looking at both places, default 2)."""
    params = point.params
    label = "point {!r}: params".format(point.name)
    if "yaw_2" in params:
        params["yaw_2"] = _number(params["yaw_2"], label + " yaw_2")
        if abs(params["yaw_2"]) > 3.1416:
            raise ValueError("{} yaw_2 must be within -pi..pi radians".format(label))
    for key in ("ahead_x", "ahead_x_2"):
        if key in params:
            value = params[key]
            if (not isinstance(value, (list, tuple)) or len(value) != 2
                    or not all(0 <= _number(v, label + " " + key) <= 1 for v in value) or value[0] >= value[1]):
                raise ValueError("{} {} must be [left, right] fractions of the width".format(label, key))
    if "sign_tries" in params:
        tries = params["sign_tries"]
        if isinstance(tries, bool) or not isinstance(tries, int) or tries < 1:
            raise ValueError("{} sign_tries must be a whole number >= 1".format(label))


def _views_params(point):
    """A row of bikes seen from the point turned on the spot (mission.Runner.look_around): params views, the yaws
    (radians) turned to after the point's own pose, at a station of tasks [bikes] on the Dabai without names;
    views_depth, how far the row is from the car (m): its bearings taken from the car's centre, not the camera."""
    params = point.params
    label = "point {!r}: params".format(point.name)
    if "views" in params:
        views = params["views"]
        if (point.kind != "station" or point.tasks != ["bikes"] or params.get("camera", "dabai") != "dabai"
                or "names" in params or not isinstance(views, list) or not views):
            raise ValueError("{} views (the yaws in radians the car also turns to on the spot, after its own pose, to "
                             "see the row of bikes) is for a station with tasks [bikes] on the Dabai, without names, "
                             "and must be a nonempty list".format(label))
        params["views"] = [_number(yaw, label + " views") for yaw in views]
        if any(abs(yaw) > 3.1416 for yaw in params["views"]):
            raise ValueError("{} views must be within -pi..pi radians".format(label))
    if "views_depth" in params:
        depth = _number(params["views_depth"], label + " views_depth")
        if "views" not in params or not 0.3 <= depth <= 5.0:
            raise ValueError("{} views_depth (how far the row of bikes is from the car, m: its bearings taken from the "
                             "car's centre, not the camera) goes with params views and must be 0.3-5.0 "
                             "(got {!r})".format(label, params["views_depth"]))
        params["views_depth"] = depth


def _street_params(point):
    """people needs params street; bikes street or area: parking. All points with the same street look at the same
    street (e.g. from both sides): sentences.Summary merges their looks."""
    label = "point {!r}".format(point.name)
    street = point.params.get("street")
    if "street" in point.params and (not isinstance(street, str) or not street.strip()):
        raise ValueError("{}: params street must be a street name such as A".format(label))
    if "people" in point.tasks and street is None:
        raise ValueError("{}: task 'people' needs params 'street' (A, B: which street it looks at)".format(label))
    if "bikes" in point.tasks and street is None and point.params.get("area") != "parking":
        raise ValueError("{}: task 'bikes' needs params 'street' or area: parking".format(label))


def _names_params(point, points):
    """params names {fire point: [x1, y1, x2, y2]}: the roof plates of those buildings are read here (the building's
    box in this point's picture, fractions of the image), at a station or a light."""
    label = "point {!r}: params names".format(point.name)
    names = point.params["names"]
    if point.kind not in ("station", "light"):
        raise ValueError("{}: names can be read only at a station or light point".format(label))
    if not isinstance(names, dict) or not names:
        raise ValueError("{} must be a dict {{fire point: [x1, y1, x2, y2]}}".format(label))
    for name, box in names.items():
        if name not in points:
            raise ValueError("{}: unknown point {!r}".format(label, name))
        if points[name].kind != "station" or "fire" not in points[name].tasks:
            raise ValueError("{}: {!r} must be a station with task 'fire'".format(label, name))
        what = "{} {}".format(label, name)
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("{} must be [x1, y1, x2, y2]".format(what))
        box = [_number(v, what) for v in box]
        if not all(0 <= v <= 1 for v in box):
            raise ValueError("{} must be fractions of the image (0..1)".format(what))
        if not (box[0] < box[2] and box[1] < box[3]):
            raise ValueError("{} must have x1 < x2 and y1 < y2".format(what))
        names[name] = box


def build(cfg: dict) -> Mission:
    """Build an independent mission, reporting configuration errors by name."""
    _keys(cfg, ("start", "budget", "nav", "points", "main", "branch", "routes"),
          "mission")

    defaults = {
        "limit_s": 300.0,
        "margin_s": 15.0,
        "speed_mps": 0.2,
        "path_factor": 1.3,
    }
    budget_cfg = cfg.get("budget", {})
    _keys(budget_cfg, list(defaults) + ["skip"], "budget")
    budget = {}
    for key, default in defaults.items():
        budget[key] = _number(budget_cfg.get(key, default), "budget: " + key)
        if key == "margin_s":
            if not 0 <= budget[key] < budget["limit_s"]:
                raise ValueError("budget: margin_s must be >= 0 and < limit_s")
        elif not budget[key] > 0:
            raise ValueError("budget: {} must be > 0".format(key))
    # skip: false = no station is skipped by the budget's forecast (11-22, user: "把这个跳过的机制取消掉"); the round
    # still stops at limit_s - margin_s
    budget["skip"] = budget_cfg.get("skip", True)
    if not isinstance(budget["skip"], bool):
        raise ValueError("budget: skip must be true or false")

    # nav: via points passed through (Mission.pass_xy_m / pass_yaw_rad): both > 0, or the block left out (off)
    nav_cfg = cfg.get("nav", {})
    _keys(nav_cfg, ("pass_xy_m", "pass_yaw_rad"), "nav")
    nav = {}
    for key in ("pass_xy_m", "pass_yaw_rad"):
        nav[key] = _number(nav_cfg.get(key, 0.0), "nav: " + key)
        if not nav[key] >= 0:
            raise ValueError("nav: {} must be >= 0".format(key))
    if (nav["pass_xy_m"] > 0) != (nav["pass_yaw_rad"] > 0):
        raise ValueError("nav: pass_xy_m and pass_yaw_rad go together (both > 0, or neither)")
    if nav["pass_xy_m"] > 0.3 or nav["pass_yaw_rad"] > 1.0:
        raise ValueError("nav: pass_xy_m at most 0.3 m and pass_yaw_rad at most 1.0 rad (a via passed that far off "
                         "is not on the way any more)")

    start = _pose(cfg.get("start"), "start")
    points_cfg = _mapping(cfg.get("points"), "points")
    if not points_cfg:
        raise ValueError("points must be a nonempty dict")

    points = {}
    for name, data in points_cfg.items():
        label = "point {!r}".format(name)
        if not isinstance(name, str):
            raise ValueError("{}: name must be a string".format(label))
        _keys(data, ("kind", "pose", "tasks", "params", "work_s",
                     "value", "required"), label)
        kind = data.get("kind")
        if kind not in KINDS:
            raise ValueError("{}: unknown kind {!r}".format(label, kind))
        pose = _pose(data.get("pose"), label + ": pose")
        tasks = data.get("tasks", [])
        if kind != "station" and "tasks" in data:
            raise ValueError("{}: only station points can have tasks".format(label))
        if not isinstance(tasks, list):
            raise ValueError("{}: tasks must be a list".format(label))
        if kind == "station" and not tasks and "names" not in (data.get("params") or {}):
            raise ValueError("{}: station requires at least one task (or params names)".format(label))
        for task in tasks:
            if task not in TASKS:
                raise ValueError("{}: unknown task {!r}".format(label, task))
        params = _mapping(data.get("params", {}), label + ": params")
        if "stop" in params and (kind != "via" or not isinstance(params["stop"], bool)):
            raise ValueError("{}: params stop (true: stop there even when nav passes via points) is for via points "
                             "and must be true or false".format(label))
        if params.get("camera", "dabai") not in CAMERAS:
            raise ValueError("{}: params camera must be one of {} (got {!r})".format(
                label, ", ".join(CAMERAS), params["camera"]))
        if "dabai" in params:           # the Dabai's view when the mono gives no picture (mission.Runner.look)
            if params.get("camera") != "mono":
                raise ValueError("{}: params dabai (the Dabai's view when the mono gives no picture) is for "
                                 "camera: mono stations".format(label))
            view = _mapping(params["dabai"], label + ": params dabai")
            _number(view.get("yaw"), label + ": params dabai yaw")
            if "camera" in view or "dabai" in view:
                raise ValueError("{}: params dabai cannot set camera or dabai".format(label))
        if "exposure" in params:        # the Dabai's colour exposure for this point's pictures (mission.Exposure)
            e = params["exposure"]
            if (kind not in ("station", "light") or isinstance(e, bool) or not isinstance(e, int)
                    or not 0 <= e <= EXPOSURE_MAX):
                raise ValueError("{}: params exposure (the Dabai's colour exposure for this point's pictures: 0 auto, "
                                 "1-{} fixed, in 0.1 ms) must be a whole number 0-{} at a station or a light "
                                 "(got {!r})".format(label, EXPOSURE_MAX, EXPOSURE_MAX, e))
        if "nav" in params:             # DWA parameters for the goal to this point (mission.Runner.point_nav)
            dwa = params["nav"]         # (not `nav`: that is the mission's block, above)
            if not isinstance(dwa, dict) or not dwa:
                raise ValueError("{}: params nav must be a mapping of DWAPlannerROS parameters".format(label))
            for key, value in dwa.items():
                if key not in NAV_KEYS:
                    raise ValueError("{}: params nav {!r} is not one of {}".format(label, key, ", ".join(sorted(NAV_KEYS))))
                lo, hi = NAV_KEYS[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
                    raise ValueError("{}: params nav {} must be a number {}-{} (got {!r})".format(label, key, lo, hi, value))
        work_s = _number(data.get("work_s", 0), label + ": work_s")
        if not work_s >= 0:
            raise ValueError("{}: work_s must be >= 0".format(label))
        value = _number(data.get("value", 0), label + ": value")
        if not value >= 0:
            raise ValueError("{}: value must be >= 0".format(label))
        points[name] = Point(
            name=name, kind=kind, pose=pose, tasks=list(tasks),
            params=copy.deepcopy(params), work_s=work_s, value=value,
            required=True if kind in ("light", "park")
            else copy.deepcopy(data.get("required", False)),
        )

    for point in points.values():
        _street_params(point)
        _views_params(point)
        if "names" in point.params:
            _names_params(point, points)

    main = _names(cfg.get("main"), points, "main")
    routes_cfg = _mapping(cfg.get("routes", {}), "routes")
    routes = {}
    for name, route in routes_cfg.items():
        label = "route {!r}".format(name)
        if not isinstance(name, str):
            raise ValueError("{}: name must be a string".format(label))
        route = _names(route, points, label)
        if points[route[-1]].kind != "park":
            raise ValueError("{} must end at a park point".format(label))
        for point_name in route[:-1]:
            if points[point_name].kind == "park":
                raise ValueError(
                    "{}: park point {!r} must appear only at the end".format(
                        label, point_name))
        routes[name] = route

    branch = None
    if "branch" in cfg:
        data = cfg["branch"]
        _keys(data, ("point", "present", "absent", "unseen"), "branch")
        name = data.get("point")
        if not isinstance(name, str) or name not in points:
            raise ValueError("branch: unknown point {!r}".format(name))
        if name != main[-1]:
            raise ValueError(
                "branch point {!r} must be the last point of main".format(name))
        point = points[name]
        if point.kind != "station" or "noentry" not in point.tasks:
            raise ValueError(
                "branch point {!r} must be a station with task 'noentry'".format(name))
        for key in ("present", "absent", "unseen"):
            route_name = data.get(key, data.get("absent")) if key == "unseen" else data.get(key)
            if not isinstance(route_name, str) or route_name not in routes:
                raise ValueError("branch: unknown route {!r} ({})".format(
                    route_name, key))
        branch = Branch(name, data["present"], data["absent"],
                        data.get("unseen", data["absent"]))
        point.required = True
        _sign_params(point)
    else:
        if points[main[-1]].kind != "park":
            raise ValueError("main must end at a park point (no branch)")
        routes = {}

    return Mission(start=start, points=points, main=main, routes=routes,
                   branch=branch, **budget, **nav)


def load(path: str) -> Mission:
    """Load JSON or safe YAML using UTF-8, then validate the configuration."""
    try:
        extension = os.path.splitext(path)[1]
        if extension not in (".json", ".yaml", ".yml"):
            raise ValueError("unsupported mission extension {!r}".format(extension))
        if extension == ".json":
            with open(path, "r", encoding="utf-8") as stream:
                cfg = json.load(stream)
        else:
            import yaml
            with open(path, "r", encoding="utf-8") as stream:
                cfg = yaml.safe_load(stream)
    except Exception as exc:
        raise ValueError("mission {!r}: {}".format(path, exc)) from exc
    return build(cfg)
