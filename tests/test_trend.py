"""The verdicts, on made-up histories with the rover's level of noise."""
import numpy as np
import pytest

from telltale.scenario import temperature
from telltale.trend import assess, naive_alarm

DAYS = list(range(30))
TEMPS = [temperature(d) for d in DAYS]


def history(fn, seed=0, noise=0.02):
    rng = np.random.default_rng(seed)
    return [max(0.0, fn(d) + rng.normal(0, noise)) if fn(d) else 0.0 for d in DAYS]


@pytest.mark.parametrize("seed", range(20))
def test_temperature_movement_is_not_growth(seed):
    w = history(lambda d: 1.3 - 0.05 * (TEMPS[d] - 18), seed)
    assert assess(DAYS, w, TEMPS).status == "breathing"
    assert naive_alarm(w)  # the simple rule cries wolf on the same data


@pytest.mark.parametrize("seed", range(20))
def test_growth_is_found_under_temperature_movement(seed):
    w = history(lambda d: 1.0 + 0.03 * d - 0.05 * (TEMPS[d] - 18), seed)
    v = assess(DAYS, w, TEMPS)
    assert v.status == "growing" and v.severity == "warning"
    assert v.rate_mm_per_day == pytest.approx(0.03, abs=0.004)


def test_other_verdicts():
    assert assess(DAYS, history(lambda d: 0.7), TEMPS).status == "stable"
    assert assess(DAYS, [0.0] * 30, TEMPS).status == "no_crack"
    v = assess(DAYS, history(lambda d: 0.8 + 0.0035 * d * d), TEMPS)
    assert v.status == "accelerating" and v.severity == "critical"
    w = history(lambda d: 0 if d < 12 else 0.5 + 0.05 * (d - 12))
    v = assess(DAYS, w, TEMPS)
    assert v.status == "growing" and v.first_seen_day == 12
    v = assess(DAYS[:14], w[:14], TEMPS[:14])
    assert v.status == "watching" and v.severity == "warning"


def test_empty_history():
    assert assess([], [], []).status == "no_crack"
