"""The monitored corridor as a Cyberwave scene: UGV Beast twin, docked camera, wall panels.

Scene, one environment:
  * waveshare/ugv-beast         the rover
  * cyberwave/standard-cam      inspection camera, docked to the rover, facing left
  * two wall slabs              plain boxes
  * six wall panels             GLB meshes whose texture is that day's crack

`build` makes the scene.
"""

from __future__ import annotations

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import panel
from .patrol import DOCK
from .scenario import CAMERA_Z, CORRIDOR_LENGTH, PANEL_Z, SITES, WALL_Y, Site

ROVER = "waveshare/ugv-beast"
CAMERA = "cyberwave/standard-cam"
# The camera twin hangs off the rover's left side: over the middle, the rover's own mast
# fills the view. Its lens sits 34 mm forward of the docking point.
CAMERA_LEFT = 0.175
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
