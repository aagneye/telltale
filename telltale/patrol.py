"""One day's round: drive the corridor, stop at every site, photograph, measure.

This file knows nothing about which simulator (or robot) it is driving. Anything
with the four `Robot` methods below will do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from . import vision
from .scenario import CORRIDOR_LENGTH, PANEL_H, PANEL_W, PANEL_Z, SITES, WALL_Y, Site

MAX_V, MAX_W = 0.30, 1.0  # inside the UGV Beast's 0.35 m/s and 2.0 rad/s limits
DOCK = (0.35, 0.0)
TURN_X = CORRIDOR_LENGTH - 0.5


class Robot(Protocol):
    focal_px: float  # inspection camera focal length
    camera_left: float  # how far the lens sits to the left of the rover's centre, m
    standoff: float  # lens to wall when parked at a site, m
    min_turn: float  # slowest turn command that still moves it, rad/s
    heading_tol: float  # rad

    def odometry(self) -> tuple[float, float, float]: ...
    def drive(self, v: float, w: float, seconds: float) -> None: ...
    def photo(self) -> np.ndarray | None: ...
    def note(self, text: str) -> None: ...


@dataclass
class Visit:
    site: Site
    measurement: vision.Measurement | None
    photo: np.ndarray | None
    drift_m: float  # how far odometry had wandered when the markers corrected it


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _panel_to_world(site: Site, mm: np.ndarray) -> np.ndarray:
    x = site.side * (mm[:, 0] / 1000 - PANEL_W / 2) + site.x
    return np.stack([x, np.full(len(mm), site.side * WALL_Y),
                     PANEL_Z + PANEL_H / 2 - mm[:, 1] / 1000], 1)


def pose_from_markers(s: vision.Sighting, focal: float, size, camera_left: float = 0.0) -> tuple[float, float, float] | None:
    """Rover pose in the building, from where the wall markers appear in a photo."""
    site = SITES[s.site_index]
    h, w = size
    K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
    # Solve in the flat panel frame, where the planar solver is well behaved.
    flat = np.stack([s.corners_mm[:, 0] / 1000 - PANEL_W / 2,
                     PANEL_H / 2 - s.corners_mm[:, 1] / 1000, np.zeros(len(s.corners_mm))], 1)
    ok, rvec, tvec = cv2.solvePnP(flat, s.corners_px, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    R = cv2.Rodrigues(rvec)[0]
    pos = (-R.T @ tvec).ravel()  # panel frame: x right, y up, z out of the wall
    fwd = R.T @ [0, 0, 1.0]
    x = site.x + site.side * pos[0]
    y = site.side * (WALL_Y - pos[2])
    heading = math.atan2(-site.side * fwd[2], site.side * fwd[0])
    yaw = wrap(heading - math.pi / 2)  # the camera looks out of the left side
    return x + camera_left * math.sin(yaw), y - camera_left * math.cos(yaw), yaw


class Patrol:
    def __init__(self, robot: Robot):
        self.robot = robot
        self.fix = (0.0, 0.0, 0.0)  # odometry frame -> building frame
        self.lane = WALL_Y - robot.standoff - robot.camera_left

    def pose(self) -> tuple[float, float, float]:
        x, y, a = self.robot.odometry()
        fx, fy, fa = self.fix
        return (fx + math.cos(fa) * x - math.sin(fa) * y,
                fy + math.sin(fa) * x + math.cos(fa) * y, wrap(a + fa))

    def _correct(self, seen: tuple[float, float, float]) -> float:
        now = self.pose()
        ox, oy, oa = self.robot.odometry()
        fa = wrap(seen[2] - oa)
        self.fix = (seen[0] - (math.cos(fa) * ox - math.sin(fa) * oy),
                    seen[1] - (math.sin(fa) * ox + math.cos(fa) * oy), fa)
        return math.hypot(seen[0] - now[0], seen[1] - now[1])

    def face(self, heading: float) -> None:
        for _ in range(200):
            err = wrap(heading - self.pose()[2])
            if abs(err) < self.robot.heading_tol:
                break
            w = math.copysign(min(MAX_W, max(self.robot.min_turn, 1.8 * abs(err))), err)
            self.robot.drive(0.0, w, min(0.1, abs(err / w)))
        self.robot.drive(0.0, 0.0, 0.1)

    def go_to(self, x: float, y: float, tol: float = 0.015) -> None:
        for _ in range(600):
            px, py, pa = self.pose()
            dist = math.hypot(x - px, y - py)
            if dist < tol:
                break
            err = wrap(math.atan2(y - py, x - px) - pa)
            back = abs(err) > math.pi / 2 and dist < 0.25  # short overshoot: reverse
            if back:
                err = wrap(err + math.pi)
            if abs(err) > 0.35 and dist > 0.04:
                self.face(pa + err)
                continue
            v = min(MAX_V, max(0.05, 1.2 * dist)) * (-1 if back else 1)
            self.robot.drive(v, max(-MAX_W, min(MAX_W, 2.0 * err)), min(0.1, dist / abs(v)))
        self.robot.drive(0.0, 0.0, 0.1)

    def _look(self) -> tuple[np.ndarray | None, vision.Sighting | None]:
        photo = self.robot.photo()
        return photo, None if photo is None else vision.find_site(photo)

    def visit(self, site: Site) -> Visit:
        """Line up with a site, using its own markers to correct the approach."""
        heading = 0.0 if site.side > 0 else math.pi
        # If slip left the rover too close to see the markers, look from further
        # back, then from further back to either side.
        fallback = iter([(0.0, 0.15), (0.15, 0.15), (-0.15, 0.15)])
        dx = back = 0.0
        drift, photo, sighting = 0.0, None, None
        for _ in range(7):
            self.go_to(site.x + dx, site.side * (self.lane - back))
            self.face(heading)
            photo, sighting = self._look()
            if sighting is None:
                step = next(fallback, None)
                if step is None:
                    break
                dx, back = step
                continue
            seen = pose_from_markers(sighting, self.robot.focal_px, photo.shape[:2], self.robot.camera_left)
            if seen is None:
                break
            drift = max(drift, self._correct(seen))
            x, y, a = self.pose()
            if (sighting.site_index == site.index and abs(x - site.x) < 0.04
                    and abs(y - site.side * self.lane) < 0.05 and abs(wrap(a - heading)) < 0.06):
                break
            dx = back = 0.0
        m = None
        if sighting is not None and sighting.site_index == site.index:
            m = vision.measure(photo, sighting)
        self.robot.note(f"{site.id} {site.name}: " + (
            "not readable" if m is None else "no crack" if m.width_mm == 0
            else f"{m.width_mm:.2f} mm wide, {m.length_mm:.0f} mm long"))
        return Visit(site, m, photo, drift)

    def run(self) -> list[Visit]:
        visits = [self.visit(s) for s in SITES if s.side > 0]
        self.go_to(TURN_X, self.lane)
        self.go_to(TURN_X, -self.lane)
        visits += [self.visit(s) for s in SITES if s.side < 0]
        self.go_to(*DOCK, tol=0.04)
        self.face(0.0)
        return visits
