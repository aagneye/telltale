"""Local stand-in for the Cyberwave simulation: same corridor, same camera, no account.

The renderer is MuJoCo, the engine Cyberwave's cloud simulation uses. Motion here is
kinematic with wheel slip added; full physics is what the Cyberwave backend is for.
"""

from __future__ import annotations

import math
from typing import Callable

import cv2
import mujoco
import numpy as np

from . import panel
from .patrol import DOCK
from .scenario import CAMERA_Z, CORRIDOR_LENGTH, PANEL_Z, SITES, STANDOFF, WALL_Y

WIDTH, HEIGHT, FOVY = 1280, 720, 58.72  # cyberwave/standard-cam


def _panel_obj() -> bytes:
    v, n, uv, tri = panel.panel_mesh()
    rows = [f"v {a:.6f} {b:.6f} {c:.6f}" for a, b, c in v]
    rows += [f"vt {a:.6f} {b:.6f}" for a, b in uv]
    rows += [f"vn {a:.3f} {b:.3f} {c:.3f}" for a, b, c in n]
    rows += ["f " + " ".join(f"{i + 1}/{i + 1}/{i + 1}" for i in t) for t in tri]
    return "\n".join(rows).encode()


def _scene_xml() -> str:
    L, t = CORRIDOR_LENGTH / 2, 0.06
    tex = "".join(f'<texture name="{s.id}" type="2d" file="{s.id}.png"/>'
                  f'<material name="{s.id}" texture="{s.id}" specular="0" shininess="0"/>' for s in SITES)
    slabs = "".join(
        f'<body pos="{s.x} {s.side * WALL_Y} {PANEL_Z}" euler="0 0 {0 if s.side > 0 else 180}">'
        f'<geom type="mesh" mesh="panel" material="{s.id}" contype="0" conaffinity="0"/></body>' for s in SITES)
    walls = "".join(
        f'<geom type="box" size="{L} {t} 0.40" pos="{L} {sy * (WALL_Y + t + 0.011)} 0.40" material="paint"/>'
        f'<geom type="box" size="{L} 0.006 0.03" pos="{L} {sy * (WALL_Y + 0.006)} 0.03" rgba=".30 .33 .37 1"/>'
        for sy in (1, -1))
    tracks = "".join(
        f'<geom type="box" size=".115 .022 .034" pos="0 {y} .040" rgba=".10 .10 .11 1"/>' + "".join(
            f'<geom type="cylinder" size=".030 .024" pos="{x} {y} .040" euler="90 0 0" rgba=".22 .22 .24 1"/>'
            for x in (-.09, -.03, .03, .09)) for y in (.095, -.095))
    return f"""
<mujoco>
  <compiler angle="degree"/>
  <visual><global offwidth="1280" offheight="720"/><quality offsamples="8" shadowsize="2048"/>
    <headlight ambient=".50 .50 .50" diffuse=".30 .30 .30" specular="0 0 0"/><map znear="0.005" zfar="30"/></visual>
  <asset>
    <mesh name="panel" file="panel.obj"/>{tex}
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".10 .12 .15" rgb2=".04 .05 .06" width="64" height="384"/>
    <texture name="tiles" type="2d" builtin="checker" rgb1=".36 .37 .38" rgb2=".33 .34 .35" width="256" height="256"/>
    <material name="floor" texture="tiles" texrepeat="12 3" reflectance=".06" specular=".1"/>
    <material name="paint" rgba=".70 .69 .66 1" specular="0"/>
  </asset>
  <worldbody>
    <light pos="1.5 0 2.4" dir="0 0 -1" diffuse=".34 .34 .32" castshadow="true" cutoff="70"/>
    <light pos="4.5 0 2.4" dir="0 0 -1" diffuse=".34 .34 .32" castshadow="true" cutoff="70"/>
    <geom type="box" size="{L} {WALL_Y + .15} .02" pos="{L} 0 -.02" material="floor"/>
    <geom type="box" size=".14 .16 .006" pos="{DOCK[0]} 0 .004" rgba=".13 .55 .42 1"/>
    {walls}{slabs}
    <body name="rover" mocap="true" pos="{DOCK[0]} 0 0">
      {tracks}
      <geom type="box" size=".100 .070 .030" pos="0 0 .075" rgba=".82 .84 .86 1"/>
      <geom type="box" size=".055 .050 .012" pos="-.02 0 .115" rgba=".16 .17 .19 1"/>
      <geom type="cylinder" size=".008 .060" pos="0 -.02 .185" rgba=".25 .26 .28 1"/>
      <geom type="box" size=".030 .012 .020" pos="0 -.016 {CAMERA_Z}" rgba=".93 .45 .13 1"/>
      <camera name="inspect" pos="0 0 {CAMERA_Z}" xyaxes="1 0 0 0 0 1" fovy="{FOVY}"/>
      <camera name="follow" pos="-.95 -.02 .72" xyaxes="0 -1 0 .52 0 .85" fovy="52"/>
    </body>
    <camera name="overview" pos="{L} -2.05 3.5" xyaxes="1 0 0 0 .87 .50" fovy="54"/>
  </worldbody>
</mujoco>"""


class LocalRobot:
    """Implements patrol.Robot on a local MuJoCo scene."""

    focal_px = HEIGHT / 2 / math.tan(math.radians(FOVY / 2))
    camera_left, standoff = 0.0, STANDOFF
    min_turn, heading_tol = 0.12, 0.02

    def __init__(self, day: int, on_step: Callable[["LocalRobot", float], None] | None = None):
        self.day, self.on_step = day, on_step
        self.rng = np.random.default_rng(100 + day)
        assets = {"panel.obj": _panel_obj()}
        for s in SITES:
            bgr = cv2.cvtColor(panel.render(s, day), cv2.COLOR_RGB2BGR)
            assets[f"{s.id}.png"] = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
        self.model = mujoco.MjModel.from_xml_string(_scene_xml(), assets)
        # Daylight changes from day to day; the markers have to absorb it.
        self.model.vis.headlight.ambient[:] *= self.rng.uniform(0.85, 1.15)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.true = np.array([DOCK[0], DOCK[1], 0.0])
        self.odom = self.true.copy()
        self.slip = self.rng.normal(0, [0.02, 0.02])  # today's floor: distance, turning
        self.pull = self.rng.normal(0, 0.012)  # rad per metre driven
        self.log: list[str] = []
        self._place()

    def _place(self) -> None:
        x, y, a = self.true
        self.data.mocap_pos[0] = [x, y, 0]
        self.data.mocap_quat[0] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
        mujoco.mj_forward(self.model, self.data)

    def odometry(self) -> tuple[float, float, float]:
        return tuple(self.odom)

    def drive(self, v: float, w: float, seconds: float) -> None:
        def step(p: np.ndarray, v: float, w: float) -> None:
            mid = p[2] + w * seconds / 2
            p += [v * math.cos(mid) * seconds, v * math.sin(mid) * seconds, w * seconds]

        step(self.odom, v, w)
        n = self.rng.normal(0, 0.03, 2)
        step(self.true, v * (1 + self.slip[0] + n[0]), w * (1 + self.slip[1] + n[1]) + self.pull * v)
        self._place()
        if self.on_step:
            self.on_step(self, seconds)

    def render(self, camera: str) -> np.ndarray:
        self.renderer.update_scene(self.data, camera)
        return self.renderer.render()

    def photo(self) -> np.ndarray:
        """Average of four exposures, with lens softness, sensor noise and JPEG loss."""
        clean = cv2.GaussianBlur(cv2.cvtColor(self.render("inspect"), cv2.COLOR_RGB2BGR), (0, 0), 0.6)
        total = np.zeros(clean.shape, np.float32)
        for _ in range(4):
            noise = self.rng.standard_normal(clean.shape, np.float32) * 3.0
            shot = np.clip(clean + noise, 0, 255).astype(np.uint8)
            jpg = cv2.imencode(".jpg", shot, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
            total += cv2.imdecode(jpg, 1)
        return (total / 4).round().astype(np.uint8)

    def note(self, text: str) -> None:
        self.log.append(text)

    def close(self) -> None:
        self.renderer.close()
