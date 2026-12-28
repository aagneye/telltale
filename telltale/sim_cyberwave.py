"""Runs the same patrol on Cyberwave: UGV Beast twin, docked camera, cloud MuJoCo.

Scene, one environment:
  * waveshare/ugv-beast         the rover
  * cyberwave/standard-cam      inspection camera, docked to the rover, facing left
  * two wall slabs              plain boxes
  * six wall panels             GLB meshes whose texture is that day's crack

`build` makes the scene, `check` exports it and looks through the camera locally for
free, and `CyberwaveRobot` drives the billed cloud simulation.
"""

from __future__ import annotations

import json
import math
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import panel, vision
from .patrol import DOCK
from .scenario import CAMERA_Z, CORRIDOR_LENGTH, PANEL_Z, SITES, WALL_Y, Site

ROVER = "waveshare/ugv-beast"
CAMERA = "cyberwave/standard-cam"
# The camera twin hangs off the rover's left side: over the middle, the rover's own mast
# fills the view. Its lens sits 34 mm forward of the docking point.
CAMERA_LEFT = 0.175
STANDOFF = 0.30  # lens to wall; closer than the local simulator because frames arrive at 640 x 360
# The rover model spawns 77 mm above the floor and settles once physics runs.
SETTLES = 0.077
MOUNT = [0.0, CAMERA_LEFT - 0.034, CAMERA_Z - 0.118 + SETTLES]
STATE = Path("runs/cyberwave_scene.json")
BUILD = Path("runs/glb")
SIM = {"supported_simulation_backends": ["playground", "mujoco"], "fixed_base": True}


def _client(environment_id: str | None = None):
    from cyberwave import Cyberwave
    from dotenv import load_dotenv

    load_dotenv(Path(".env"))
    return Cyberwave(environment_id=environment_id) if environment_id else Cyberwave()


def load_scene() -> dict:
    if not STATE.exists():
        raise SystemExit("No Cyberwave scene yet. Run: python -m telltale cloud-build")
    return json.loads(STATE.read_text())


_state_lock = threading.Lock()


def _save(scene: dict) -> None:
    with _state_lock:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(scene, indent=1))


def _quat_z(deg: float) -> dict:
    a = math.radians(deg) / 2
    return {"rotation_w": math.cos(a), "rotation_x": 0.0, "rotation_y": 0.0, "rotation_z": math.sin(a)}


def _wall_glb(path: Path) -> Path:
    """A plain 6 m slab. Kept as one convex box so its collision shape is exact."""
    import pygltflib as g

    sx, sy, sz = CORRIDOR_LENGTH / 2, 0.05, 0.4  # Z-up, see panel.write_glb
    corners = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)], np.float32)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    v = np.concatenate([corners[list(q)] for q in quads])
    tri = np.concatenate([[[4 * i, 4 * i + 1, 4 * i + 2], [4 * i, 4 * i + 2, 4 * i + 3]] for i in range(6)])
    a, b = v.tobytes(), tri.astype(np.uint32).tobytes()
    doc = g.GLTF2(
        scene=0, scenes=[g.Scene(nodes=[0])], nodes=[g.Node(mesh=0, name="wall")],
        meshes=[g.Mesh(primitives=[g.Primitive(attributes=g.Attributes(POSITION=0), indices=1, material=0)])],
        accessors=[g.Accessor(bufferView=0, componentType=g.FLOAT, count=len(v), type=g.VEC3,
                              min=v.min(0).tolist(), max=v.max(0).tolist()),
                   g.Accessor(bufferView=1, componentType=g.UNSIGNED_INT, count=tri.size, type=g.SCALAR)],
        materials=[g.Material(pbrMetallicRoughness=g.PbrMetallicRoughness(
            baseColorFactor=[0.70, 0.69, 0.66, 1.0], metallicFactor=0.0, roughnessFactor=1.0))],
        bufferViews=[g.BufferView(buffer=0, byteOffset=0, byteLength=len(a), target=g.ARRAY_BUFFER),
                     g.BufferView(buffer=0, byteOffset=len(a), byteLength=len(b), target=g.ELEMENT_ARRAY_BUFFER)],
        buffers=[g.Buffer(byteLength=len(a) + len(b))])
    doc.set_binary_blob(a + b)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save_binary(str(path))
    return path


def _make_asset(cw, name: str, description: str, glb: Path) -> str:
    asset = cw.assets.create(name=name, description=description, **SIM)
    try:
        # SDK 0.7.8's assets.upload_glb hands its client an open file, which the
        # client rejects. The same endpoint accepts (name, bytes).
        cw.api.src_app_api_assets_upload_glb(str(asset.uuid), file=(glb.name, glb.read_bytes()))
    except Exception:
        cw.assets.delete(str(asset.uuid))
        raise
    return str(asset.uuid)


def _hang_panel(cw, scene: dict, site: Site, day: int) -> None:
    """Put this day's version of a panel on the wall, replacing the previous one."""
    # A twin keeps the mesh its asset had when it was created, so a changed wall
    # needs a new asset and twin rather than a new upload to the old one.
    key = [round(site.width_mm(day), 4), round(site.extent(day), 4)]
    old = scene["panels"].get(site.id)
    if old and old["look"] == key:
        return
    glb = panel.write_glb(site, day, BUILD / f"{site.id}_day{day:02d}.glb")
    asset = _make_asset(cw, f"Telltale {site.id} day {day}", f"Wall panel, {site.name}, day {day}", glb)
    twin = cw.twins.create(
        asset, scene["environment"], name=f"{site.id} {site.name}",
        position_x=site.x, position_y=site.side * WALL_Y, position_z=PANEL_Z,
        **_quat_z(0 if site.side > 0 else 180), **SIM)
    if old:
        scene.setdefault("replaced", []).append(old)
    scene["panels"][site.id] = {"asset": asset, "twin": str(twin.uuid), "look": key}
    _save(scene)


def set_day(cw, scene: dict, day: int) -> None:
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda site: _hang_panel(cw, scene, site, day), SITES))
    # Listed in the scene file until they are gone, so an interrupted run still
    # clears them: an old panel left on the wall would hide the new one.
    while scene.get("replaced"):
        old = scene["replaced"][-1]
        for things, key in ((cw.twins, "twin"), (cw.assets, "asset")):
            if key in old:
                things.delete(old[key])
                del old[key]
                _save(scene)
        scene["replaced"].pop()
    scene["day"] = day
    _save(scene)


def build(day: int = 0) -> dict:
    cw = _client()
    if STATE.exists():
        scene = load_scene()
    else:
        workspace = cw.config.workspace_id or cw.workspaces.list()[0].uuid
        project = cw.projects.create(name="Telltale", description="Crack monitoring rover",
                                     workspace_id=workspace)
        env = cw.environments.create(name="Telltale corridor", project_id=project.uuid,
                                     description="A corridor with six monitored wall sites")
        scene = {"environment": str(env.uuid), "panels": {}}
        _save(scene)
    env_id = scene["environment"]
    if "rover" not in scene:
        rover = cw.twin(ROVER, environment_id=env_id, name="Telltale rover")
        rover.edit_position(x=DOCK[0], y=DOCK[1], z=0.0)
        scene["rover"] = str(rover.uuid)
        _save(scene)
    if "camera" not in scene:
        cam = cw.twin(CAMERA, environment_id=env_id, name="Inspection camera")
        yaw = math.radians(90) / 2
        cw.get_scene(env_id).dock(cam, scene["rover"], "base_link", offset_position=MOUNT,
                                  offset_rotation=[0.0, 0.0, math.sin(yaw), math.cos(yaw)])
        scene["camera"] = str(cam.uuid)
        _save(scene)
    if "walls" not in scene:
        asset = _make_asset(cw, "Telltale wall", "Plain corridor wall", _wall_glb(BUILD / "wall.glb"))
        scene["walls"] = [str(cw.twins.create(
            asset, env_id, name=f"Wall {'left' if side > 0 else 'right'}",
            position_x=CORRIDOR_LENGTH / 2, position_y=side * (WALL_Y + 0.061), position_z=0.4,
            **SIM).uuid) for side in (1, -1)]
        _save(scene)
    set_day(cw, scene, day)
    return scene


def check(out: Path = Path("runs/cloud_check")) -> dict:
    """Export the Cyberwave scene, park the rover at each site here, and read it. Costs no credits."""
    import mujoco

    cw, scene = _client(), load_scene()
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene.zip").write_bytes(cw.environments.export_mujoco_scene(scene["environment"], timeout=300))
    with zipfile.ZipFile(out / "scene.zip") as z:
        root = out.resolve()
        for name in z.namelist():
            if not (out / name).resolve().is_relative_to(root):
                raise SystemExit(f"Refusing to unpack {name}: outside the folder")
        z.extractall(out)
    model = mujoco.MjModel.from_xml_path(str(next(out.rglob("mujoco_scene.xml"))))
    data = mujoco.MjData(model)
    while data.time < 1:  # let the rover settle onto the floor, as it does in the cloud
        mujoco.mj_step(model, data)
    w, h = 1280, 720
    model.vis.global_.offwidth, model.vis.global_.offheight = w, h  # the export's default is smaller
    # Exported names start with the twin's id, without dashes.
    mine = scene["camera"].replace("-", "")
    eye = next(i for i in range(model.ncam) if model.camera(i).name.startswith(mine))
    scene["fovy"] = float(model.cam_fovy[eye])  # cloud-run needs it
    _save(scene)
    report = {"cameras": {}, "sites": {}}
    with mujoco.Renderer(model, h, w) as r:
        for i in range(model.ncam):
            r.update_scene(data, i)
            cv2.imwrite(str(out / f"camera_{i}.png"), cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
            report["cameras"][model.camera(i).name] = {
                "fovy": round(float(model.cam_fovy[i]), 2), "position": data.cam_xpos[i].round(3).tolist(),
                "looks_along": (-data.cam_xmat[i].reshape(3, 3)[:, 2]).round(2).tolist()}
        body = model.body(scene["rover"].replace("-", "") + "__base_footprint").id
        q = model.jnt_qposadr[model.body_jntadr[body]]
        for site in SITES:
            data.qpos[q:q + 2] = site.x, site.side * (WALL_Y - STANDOFF - CAMERA_LEFT)
            data.qpos[q + 3:q + 7] = (1, 0, 0, 0) if site.side > 0 else (0, 0, 0, 1)
            mujoco.mj_forward(model, data)
            r.update_scene(data, eye)
            bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out / f"{site.id}.png"), bgr)
            seen = vision.find_site(bgr)
            if seen is None or SITES[seen.site_index].id != site.id:
                report["sites"][site.id] = "not readable"
            else:
                m = vision.measure(bgr, seen)
                report["sites"][site.id] = f"{m.width_mm:.2f} mm"
    return report


class CyberwaveRobot:
    """Implements patrol.Robot on the running cloud simulation."""

    def __init__(self, scene: dict, fovy: float, minutes: float = 15):
        self.cw = _client(scene["environment"])
        self.rover = self.cw.twin(twin_id=scene["rover"])
        self.camera = self.cw.twin(twin_id=scene["camera"])
        self.fovy, self.focal_px = fovy, 0.0  # set from the first frame's height
        self.camera_left, self.standoff = CAMERA_LEFT, STANDOFF
        self.min_turn, self.heading_tol = 0.25, 0.03
        self.scene, self.log = scene, []
        self.cw.affect("simulation", environment_id=scene["environment"], duration=minutes * 60)
        try:
            self._wait_for("pose", self._pose, 60)
            self._wait_for("camera", self._grab, 90)
            self.rover.locomotion.stop()  # the first command only attaches the controller
            time.sleep(3)
        except BaseException:
            self.close()  # or it would keep billing, and a retry would join the same stuck simulation
            raise

    @staticmethod
    def _wait_for(what: str, read, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            if read() is not None:
                return
            time.sleep(1)
        raise TimeoutError(f"The simulation is running but sent no {what} within {seconds:.0f} s")

    def _pose(self):
        return self.rover.get_pose()

    def _grab(self):
        frame = self.camera.get_frame("numpy", source="cloud")
        if frame is None or np.ptp(frame) <= 10:
            return None
        self.focal_px = frame.shape[0] / 2 / math.tan(math.radians(self.fovy / 2))
        return frame

    def odometry(self) -> tuple[float, float, float]:
        pose = self._pose()
        p, q = pose["position"], pose["rotation"]
        yaw = math.atan2(2 * (q["w"] * q["z"] + q["x"] * q["y"]), 1 - 2 * (q["y"] ** 2 + q["z"] ** 2))
        return p["x"], p["y"], yaw

    def drive(self, v: float, w: float, seconds: float) -> None:
        if v == 0 and w == 0:
            self.rover.locomotion.stop()
        else:
            name = ("move_forward" if v > 0 else "move_backward") if v else (
                "turn_left" if w > 0 else "turn_right")
            self.rover.publish_command(name, {"linear_x": v, "angular_z": w})  # the sign of w sets the direction
        time.sleep(seconds)

    def photo(self) -> np.ndarray | None:
        """Wait for the rover to settle, then average a few distinct frames."""
        time.sleep(1.0)
        shots = [f for f in (self._sleep_grab() for _ in range(4)) if f is not None]
        if not shots:
            return None
        return np.mean(shots, axis=0).round().astype(np.uint8)

    def _sleep_grab(self):
        time.sleep(0.25)
        return self._grab()

    def note(self, text: str) -> None:
        self.log.append(text)
        print("  " + text, flush=True)

    def raise_alert(self, site: Site, verdict) -> None:
        self.rover.alerts.create(
            name=f"{site.id} {site.name}: crack {verdict.status}", description=verdict.summary,
            severity=verdict.severity, alert_type="crack_growth", source_type="simulation",
            metadata={"site": site.id, **verdict.as_dict()})

    def publish(self, site: Site, width_mm: float, length_mm: float) -> None:
        self.rover.publish({f"{site.id}_crack_width_mm": width_mm, f"{site.id}_crack_length_mm": length_mm})

    def close(self) -> None:
        """Stop the simulation so it stops costing credits."""
        try:
            sim = self.cw.environments.simulations.get_active(self.scene["environment"])
            if sim is not None:
                sim.stop()
        finally:
            self.cw.disconnect()
