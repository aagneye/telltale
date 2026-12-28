"""Paints a wall panel for a given day and packages it as a mesh.

Cracks are drawn from an exact centreline and width profile, so every image has
a known true opening and length to test the measurement against.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree

from .scenario import PANEL_H, PANEL_W, Site

PX_PER_MM = 5.0  # wall texture resolution: 0.2 mm per texel
W_MM, H_MM = PANEL_W * 1000, PANEL_H * 1000
W_PX, H_PX = round(W_MM * PX_PER_MM), round(H_MM * PX_PER_MM)

TAG_MM = 36.0
TAG_MARGIN_MM = 10.0
TAG_QUIET_MM = 5.0
TAG_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
TAG_BLACK, TAG_WHITE = 25, 235
CRACK_VALUE = 25.0  # the inside of a crack is as dark as the printed black
VISIBLE_MM = 0.15  # thinner than this counts as closed


@dataclass
class CrackTruth:
    width_mm: float  # 95th percentile opening along the crack
    length_mm: float


def tag_origins_mm() -> list[tuple[float, float]]:
    """Top-left corner of each marker: TL, TR, BR, BL."""
    a, bx, by = TAG_MARGIN_MM, W_MM - TAG_MARGIN_MM - TAG_MM, H_MM - TAG_MARGIN_MM - TAG_MM
    return [(a, a), (bx, a), (bx, by), (a, by)]


def tag_corners_mm(k: int) -> np.ndarray:
    x, y = tag_origins_mm()[k]
    return np.array([[x, y], [x + TAG_MM, y], [x + TAG_MM, y + TAG_MM], [x, y + TAG_MM]],
                    dtype=np.float64)


@lru_cache(maxsize=32)
def _centreline(seed: int, path) -> tuple[np.ndarray, np.ndarray]:
    """A jagged crack path in mm, sampled every 0.1 mm, plus a width profile (0..1)."""
    rng = np.random.default_rng(seed)
    pts = np.array(path, dtype=float) * [W_MM, H_MM]
    rough = np.linalg.norm(pts[1] - pts[0]) * 0.07
    for _ in range(6):  # midpoint displacement
        mid = (pts[:-1] + pts[1:]) / 2
        d = np.diff(pts, axis=0)
        n = np.stack([-d[:, 1], d[:, 0]], 1) / np.linalg.norm(d, axis=1, keepdims=True)
        mid += n * rng.normal(0, rough, (len(mid), 1))
        pts = np.insert(pts, range(1, len(pts)), mid, axis=0)
        rough *= 0.52
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    t = np.arange(0, s[-1], 0.1)
    line = np.stack([np.interp(t, s, pts[:, i]) for i in (0, 1)], 1)
    line = gaussian_filter1d(line, 6, axis=0)
    wobble = gaussian_filter1d(rng.normal(size=len(line)), 80)
    wobble /= np.abs(wobble).max()
    return line, 0.86 + 0.14 * wobble


def crack_geometry(site: Site, day: int) -> tuple[np.ndarray, np.ndarray]:
    """Open part of the crack on a day: centreline (mm) and local width (mm)."""
    peak, extent = site.width_mm(day), site.extent(day)
    if peak <= 0 or extent <= 0:
        return np.zeros((0, 2)), np.zeros(0)
    line, profile = _centreline(site.seed, site.path)
    n = max(2, int(len(line) * extent))
    u = np.linspace(0, 1, n)
    taper = np.clip(np.minimum(u / 0.06, (1 - u) / 0.22), 0, 1) ** 0.6
    return line[:n], peak * profile[:n] * taper


def truth(site: Site, day: int) -> CrackTruth:
    line, width = crack_geometry(site, day)
    open_ = width >= VISIBLE_MM
    if not open_.any():
        return CrackTruth(0.0, 0.0)
    steps = np.linalg.norm(np.diff(line[open_], axis=0), axis=1)
    return CrackTruth(float(np.percentile(width[open_], 95)), float(steps.sum()))


@lru_cache(maxsize=32)
def _bare_wall(seed: int) -> np.ndarray:
    """Painted concrete with grain, blotches, pinholes and a water stain."""
    rng = np.random.default_rng(seed + 500)
    img = np.full((H_PX, W_PX), 186.0, np.float32)
    img += gaussian_filter(rng.normal(size=img.shape), 1.2).astype(np.float32) * 9
    for cells, gain in ((9, 7), (28, 4)):
        coarse = rng.normal(size=(cells, round(cells * W_PX / H_PX))).astype(np.float32)
        img += cv2.resize(coarse, (W_PX, H_PX), interpolation=cv2.INTER_CUBIC) * gain
    stain = np.zeros_like(img)
    cx, cy = rng.uniform(0.3, 0.7) * W_PX, rng.uniform(0.3, 0.7) * H_PX
    cv2.ellipse(stain, (int(cx), int(cy)), (330, 210), rng.uniform(0, 180), 0, 360, 1.0, -1)
    img -= gaussian_filter(stain, 60) * 26
    for _ in range(45):  # pinholes: dark, but round rather than long
        c = (int(rng.uniform(0, W_PX)), int(rng.uniform(0, H_PX)))
        cv2.circle(img, c, int(rng.uniform(2, 6)), float(rng.uniform(70, 130)), -1, cv2.LINE_AA)
    return img


def render(site: Site, day: int) -> np.ndarray:
    """RGB texture of the panel on a day."""
    img = _bare_wall(site.seed).copy()
    line, width = crack_geometry(site, day)
    if len(line):
        reach = width.max() / 2 + 0.5
        mask = np.zeros(img.shape, np.uint8)
        cv2.polylines(mask, [np.round(line * PX_PER_MM).astype(np.int32)], False, 1,
                      int(2 * reach * PX_PER_MM) + 4)
        ys, xs = np.nonzero(mask)
        dist, idx = cKDTree(line).query(np.stack([xs + 0.5, ys + 0.5], 1) / PX_PER_MM)
        cover = np.clip((width[idx] / 2 - dist) * PX_PER_MM + 0.5, 0, 1)
        cover *= np.minimum(1, width[idx] * PX_PER_MM)  # thinner than one texel
        img[ys, xs] = img[ys, xs] * (1 - cover) + CRACK_VALUE * cover
    rgb = np.stack([img, img * 0.985, img * 0.955], -1)
    q, t = round(TAG_QUIET_MM * PX_PER_MM), round(TAG_MM * PX_PER_MM)
    for k, (x, y) in enumerate(tag_origins_mm()):
        x0, y0 = round(x * PX_PER_MM), round(y * PX_PER_MM)
        tag = cv2.aruco.generateImageMarker(TAG_DICT, site.tag_ids[k], t)
        rgb[y0 - q:y0 + t + q, x0 - q:x0 + t + q] = TAG_WHITE
        rgb[y0:y0 + t, x0:x0 + t] = np.where(tag > 0, TAG_WHITE, TAG_BLACK)[..., None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def panel_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A 10 mm slab, face towards -y, centred on the origin.

    Returns vertices, normals, uv (v up) and triangle indices. Only the front face
    shows the texture; the rest samples one bare wall texel.
    """
    w, h, t = PANEL_W / 2, PANEL_H / 2, 0.01
    faces = [
        ([(-w, 0, -h), (w, 0, -h), (w, 0, h), (-w, 0, h)], (0, -1, 0)),
        ([(w, t, -h), (-w, t, -h), (-w, t, h), (w, t, h)], (0, 1, 0)),
        ([(-w, t, -h), (-w, 0, -h), (-w, 0, h), (-w, t, h)], (-1, 0, 0)),
        ([(w, 0, -h), (w, t, -h), (w, t, h), (w, 0, h)], (1, 0, 0)),
        ([(-w, 0, h), (w, 0, h), (w, t, h), (-w, t, h)], (0, 0, 1)),
        ([(-w, t, -h), (w, t, -h), (w, 0, -h), (-w, 0, -h)], (0, 0, -1)),
    ]
    v, n, uv, tri = [], [], [], []
    for i, (corners, normal) in enumerate(faces):
        b = len(v)
        v += corners
        n += [normal] * 4
        uv += [(0, 0), (1, 0), (1, 1), (0, 1)] if i == 0 else [(0.5, 0.01)] * 4
        tri += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    return (np.array(v, np.float32), np.array(n, np.float32),
            np.array(uv, np.float32), np.array(tri, np.uint32))


def write_glb(site: Site, day: int, path: Path) -> Path:
    """Textured panel as GLB.

    Written Z-up although glTF says Y-up: Cyberwave uses GLB coordinates as they
    are, so a standard Y-up panel ends up lying on the floor.
    """
    import pygltflib as g

    v, n, uv, tri = panel_mesh()
    uv = np.stack([uv[:, 0], 1 - uv[:, 1]], 1).astype(np.float32)  # glTF counts v downwards
    ok, png = cv2.imencode(".png", cv2.cvtColor(render(site, day), cv2.COLOR_RGB2BGR))
    assert ok
    blobs = [v.tobytes(), n.tobytes(), uv.tobytes(), tri.astype(np.uint32).tobytes(), png.tobytes()]
    views, data = [], b""
    for i, blob in enumerate(blobs):
        target = {3: g.ELEMENT_ARRAY_BUFFER, 4: None}.get(i, g.ARRAY_BUFFER)
        views.append(g.BufferView(buffer=0, byteOffset=len(data), byteLength=len(blob), target=target))
        data += blob + b"\0" * (-len(blob) % 4)
    doc = g.GLTF2(
        scene=0, scenes=[g.Scene(nodes=[0])], nodes=[g.Node(mesh=0, name=f"panel_{site.id}")],
        meshes=[g.Mesh(primitives=[g.Primitive(
            attributes=g.Attributes(POSITION=0, NORMAL=1, TEXCOORD_0=2), indices=3, material=0)])],
        accessors=[
            g.Accessor(bufferView=0, componentType=g.FLOAT, count=len(v), type=g.VEC3,
                       min=v.min(0).tolist(), max=v.max(0).tolist()),
            g.Accessor(bufferView=1, componentType=g.FLOAT, count=len(n), type=g.VEC3),
            g.Accessor(bufferView=2, componentType=g.FLOAT, count=len(uv), type=g.VEC2),
            g.Accessor(bufferView=3, componentType=g.UNSIGNED_INT, count=tri.size, type=g.SCALAR),
        ],
        materials=[g.Material(pbrMetallicRoughness=g.PbrMetallicRoughness(
            baseColorTexture=g.TextureInfo(index=0), metallicFactor=0.0, roughnessFactor=1.0))],
        textures=[g.Texture(source=0, sampler=0)], samplers=[g.Sampler()],
        images=[g.Image(bufferView=4, mimeType="image/png")],
        bufferViews=views, buffers=[g.Buffer(byteLength=len(data))],
    )
    doc.set_binary_blob(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save_binary(str(path))
    return path
