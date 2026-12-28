"""The measuring code against walls whose true crack size is known."""
import cv2
import numpy as np
import pytest

from telltale import panel, vision
from telltale.scenario import SITES

F = 640.0


def photo(site, day, dist=0.33, yaw=0.0, dx=0.0, gain=1.0, noise=2.0):
    """Pinhole view of a panel, without needing a simulator."""
    mm_px = dist * 1000 / F
    tex = cv2.GaussianBlur(cv2.cvtColor(panel.render(site, day), cv2.COLOR_RGB2BGR), (0, 0),
                           mm_px * panel.PX_PER_MM / 2.2)
    m = 1 / panel.PX_PER_MM / 1000
    place = np.array([[m, 0, -panel.W_MM / 2000 + dx], [0, m, -panel.H_MM / 2000], [0, 0, 0]])
    c, s = np.cos(yaw), np.sin(yaw)
    H = np.array([[F, 0, 640], [0, F, 360], [0, 0, 1.0]]) @ (
        np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ place + np.array([[0, 0, 0], [0, 0, 0], [0, 0, dist]]))
    img = cv2.warpPerspective(tex, H, (1280, 720), borderValue=(150, 150, 150)).astype(float) * gain
    img += np.random.default_rng(1).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("index,day", [(0, 0), (1, 14), (2, 5), (3, 29), (5, 20)])
def test_width_and_length_match_the_wall(index, day):
    m, t = vision.measure(photo(SITES[index], day)), panel.truth(SITES[index], day)
    assert m.site_index == index
    assert m.width_mm == pytest.approx(t.width_mm, abs=0.12)
    assert m.length_mm == pytest.approx(t.length_mm, rel=0.10)


@pytest.mark.parametrize("view", [dict(yaw=0.15), dict(yaw=-0.15), dict(dist=0.38), dict(dx=0.02), dict(gain=0.7)])
def test_same_crack_reads_the_same_from_another_viewpoint(view):
    site = SITES[1]
    assert vision.measure(photo(site, 10, **view)).width_mm == pytest.approx(
        vision.measure(photo(site, 10)).width_mm, abs=0.08)


def test_stains_and_pinholes_are_not_cracks():
    assert vision.measure(photo(SITES[4], 0)).width_mm == 0
    assert vision.measure(photo(SITES[5], 3)).width_mm == 0  # before its crack appears


def test_no_markers_means_no_answer():
    assert vision.measure(np.full((720, 1280, 3), 150, np.uint8)) is None
