"""Turns one photo of a wall into crack measurements in millimetres.

The four printed markers around a site do three jobs:
  * ruler      - their known size and spacing give a photo-to-wall homography
  * grey card  - their black and white give the brightness of "crack" and "paper"
  * name plate - their ids say which site this is, whatever the odometry thinks
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from skimage.filters import apply_hysteresis_threshold
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

from .panel import H_MM, TAG_DICT, TAG_MM, TAG_QUIET_MM, W_MM, tag_corners_mm, tag_origins_mm

SCALE = 4.0  # rectified pixels per mm
MIN_LENGTH_MM = 20.0
PROFILE_MM = 6.0  # half-length of the cut taken across the crack


@dataclass
class Sighting:
    site_index: int
    homography: np.ndarray  # image px -> wall mm
    mm_per_px: float
    corners_px: np.ndarray
    corners_mm: np.ndarray


@dataclass
class Measurement:
    site_index: int
    width_mm: float  # 95th percentile opening
    length_mm: float
    mm_per_px: float
    rectified: np.ndarray = field(repr=False)
    skeleton: np.ndarray = field(repr=False)  # N x 2 wall mm


_params = cv2.aruco.DetectorParameters()
_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
_detector = cv2.aruco.ArucoDetector(TAG_DICT, _params)


def find_site(bgr: np.ndarray) -> Sighting | None:
    """Locate the best-seen site in a frame. Needs at least three of its markers."""
    corners, ids, _ = _detector.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if ids is None or len(ids) == 0:
        return None
    by_site: dict[int, list[tuple[int, np.ndarray]]] = {}
    for c, i in zip(corners, ids.ravel()):
        by_site.setdefault(int(i) // 4, []).append((int(i) % 4, c.reshape(4, 2)))
    index, tags = max(by_site.items(), key=lambda kv: len(kv[1]))
    if len(tags) < 3:
        return None
    px = np.concatenate([c for _, c in tags]).astype(np.float64)
    mm = np.concatenate([tag_corners_mm(k) for k, _ in tags])
    H, _ = cv2.findHomography(px, mm, cv2.RANSAC, 1.0)
    if H is None:
        return None
    centre = np.array([[[W_MM / 2, H_MM / 2]]])
    c0 = cv2.perspectiveTransform(centre, np.linalg.inv(H))
    step = cv2.perspectiveTransform(c0 + [[[1.0, 0.0]]], H) - centre
    return Sighting(index, H, float(np.linalg.norm(step)), px, mm)


def rectify(bgr: np.ndarray, s: Sighting) -> np.ndarray:
    """Straight-on view of the panel at a fixed scale, so days line up exactly."""
    S = np.diag([SCALE, SCALE, 1.0])
    size = (round(W_MM * SCALE), round(H_MM * SCALE))
    return cv2.warpPerspective(bgr, S @ s.homography, size, flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def _tag_mask(shape, pad_mm: float) -> np.ndarray:
    mask = np.zeros(shape, bool)
    for x, y in tag_origins_mm():
        x0, y0 = (max(0, int((v - pad_mm) * SCALE)) for v in (x, y))
        x1, y1 = (int((v + TAG_MM + pad_mm) * SCALE) for v in (x, y))
        mask[y0:y1, x0:x1] = True
    return mask


def darkness(rect: np.ndarray) -> np.ndarray:
    """How crack-dark each pixel is: 0 = bare wall, 1 = as black as marker ink."""
    grey = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    ink = np.percentile(grey[_tag_mask(grey.shape, -1.0)], 5)
    # Hide the markers under wall-coloured fill before estimating the background.
    tags = _tag_mask(grey.shape, TAG_QUIET_MM + 1.5)
    filled = grey.copy()
    filled[tags] = int(np.median(grey[~tags]))
    small = cv2.resize(filled, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur(small, 31)  # 31 mm window
    bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), 4), grey.shape[::-1]).astype(np.float32)
    d = (bg - filled) / np.maximum(bg - ink, 20)
    d[tags] = 0
    return d.astype(np.float32)


def _segment(d: np.ndarray) -> np.ndarray:
    """Mask of long, thin, dark things."""
    smooth = cv2.GaussianBlur(d, (0, 0), 1.6)
    lab = label(apply_hysteresis_threshold(smooth, 0.13, 0.26), connectivity=2)
    keep = np.zeros(d.shape, bool)
    for r in regionprops(lab):
        extent = np.hypot(r.bbox[2] - r.bbox[0], r.bbox[3] - r.bbox[1]) / SCALE
        if extent >= MIN_LENGTH_MM and r.area / SCALE**2 < 0.25 * extent**2:
            keep[r.slice] |= r.image
    return keep


def _order(points: np.ndarray) -> np.ndarray:
    """Sort skeleton pixels along the crack's main direction."""
    c = points - points.mean(0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]
    return points[np.argsort(c @ axis)]


def measure(bgr: np.ndarray, sighting: Sighting | None = None) -> Measurement | None:
    """Measure the crack in a photo, or None when no site is readable."""
    s = sighting or find_site(bgr)
    if s is None:
        return None
    rect = rectify(bgr, s)
    d = darkness(rect)
    ys, xs = np.nonzero(skeletonize(_segment(d)))
    if len(xs) < MIN_LENGTH_MM * SCALE * 0.7:
        return Measurement(s.site_index, 0.0, 0.0, s.mm_per_px, rect, np.zeros((0, 2)))
    pts = _order(np.stack([xs, ys], 1).astype(np.float64))

    # Local direction of the crack from a sliding window, then a cut across it.
    k = int(3 * SCALE)
    lo, hi = np.maximum(np.arange(len(pts)) - k, 0), np.minimum(np.arange(len(pts)) + k, len(pts) - 1)
    cs = np.vstack([np.zeros(2), np.cumsum(pts, 0)])
    smooth = (cs[hi + 1] - cs[lo]) / (hi + 1 - lo)[:, None]
    tangent = np.gradient(smooth, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
    t = np.arange(-PROFILE_MM, PROFILE_MM + 1e-6, 0.25)
    at = pts[:, None, :] + normal[:, None, :] * (t * SCALE)[None, :, None]
    cut = map_coordinates(d, [at[..., 1], at[..., 0]], order=1, mode="nearest")
    # Opening = total darkness across the cut. Blur spreads the darkness but does
    # not change its sum, which is what makes sub-pixel widths readable.
    base = np.median(cut[:, np.abs(t) > 4.0], axis=1, keepdims=True)
    core = np.abs(t) <= 4.0
    width = np.maximum((cut - base)[:, core].sum(1) * 0.25, 0)
    win = int(4 * SCALE)
    if len(width) > win:  # average along 4 mm to beat down paint grain
        width = np.convolve(width, np.ones(win) / win, "valid")
    path = smooth[:: max(1, k // 2)]
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum() / SCALE
    return Measurement(s.site_index, float(np.percentile(width, 95)), float(length),
                       s.mm_per_px, rect, pts / SCALE)
