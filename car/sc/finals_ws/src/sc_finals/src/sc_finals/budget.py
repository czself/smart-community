"""Travel-time estimation and optional-stop budget planning.

A skipped stop saves its work time. Given the stops' poses and a travel function (plan(..., travel=, start=)), it
saves its detour too: the robot then drives from the stop before it straight to the one after (e.g. a second look
at a street off the way, 11-14). Without them every leg is driven as planned (the stops lie on the way)."""

import math
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class Step:
    name: str
    travel_s: float
    work_s: float
    value: float = 0.0
    required: bool = False
    pose: Optional[Tuple[float, float, float]] = None    # where the stop is (for the detour a skip saves)


def travel_s(a, b, speed_mps, path_factor=1.0, turn_rad_s=0.5) -> float:
    if speed_mps <= 0 or path_factor <= 0 or turn_rad_s <= 0:
        raise ValueError("Travel parameters must be positive.")
    distance = math.hypot(b[0] - a[0], b[1] - a[1])
    yaw_difference = (b[2] - a[2] + math.pi) % (2 * math.pi) - math.pi
    return (
        distance * path_factor / speed_mps
        + abs(yaw_difference) / turn_rad_s
    )


class Budget:
    def __init__(self, limit_s=300.0, margin_s=15.0):
        if not (limit_s > 0 and 0 <= margin_s < limit_s):
            raise ValueError("Require limit_s > 0 and 0 <= margin_s < limit_s.")
        self.limit_s = limit_s
        self.margin_s = margin_s

    @property
    def deadline(self):
        return self.limit_s - self.margin_s

    def left(self, elapsed) -> float:
        return self.deadline - elapsed

    def over(self, elapsed) -> bool:
        return elapsed >= self.deadline

    @staticmethod
    def _validate(steps):
        names = set()
        for step in steps:
            if step.travel_s < 0 or step.work_s < 0 or step.value < 0:
                raise ValueError("Step times and values must not be negative.")
            if step.name in names:
                raise ValueError("Step names must be unique.")
            names.add(step.name)

    def need(self, steps, skip=(), travel=None, start=None) -> float:
        """Time for the steps, those in skip not stopped at. travel(a, b) -> s and the start pose given (and every
        step's pose): the legs are those between the stops kept."""
        steps = list(steps)
        self._validate(steps)
        skipped = set(skip)
        work = sum(step.work_s for step in steps if step.name not in skipped)
        if travel is None or start is None or any(step.pose is None for step in steps):
            return sum(step.travel_s for step in steps) + work
        if not skipped:
            return sum(step.travel_s for step in steps) + work
        legs, prev = 0.0, start
        for step in steps:
            if step.name not in skipped:
                legs += travel(prev, step.pose)
                prev = step.pose
        return legs + work

    def plan(self, elapsed, steps, travel=None, start=None) -> list:
        """The optional steps to skip so that the rest fits into the time left: the fewest points per second saved
        first (a step's work, and with travel / start its detour too)."""
        steps = list(steps)
        self._validate(steps)
        available = self.left(elapsed)
        full = self.need(steps, (), travel, start)
        if full <= available:
            return []

        candidates = [
            (index, step, full - self.need(steps, (step.name,), travel, start))
            for index, step in enumerate(steps)
            if not step.required and step.work_s > 0
        ]
        candidates.sort(key=lambda item: (item[1].value / max(item[2], 1e-9), -item[0]))

        skipped = set()
        for _, step, _ in candidates:
            skipped.add(step.name)
            if self.need(steps, skipped, travel, start) <= available:
                break

        return [step.name for step in steps if step.name in skipped]
