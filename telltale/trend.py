"""Decides whether a crack is getting worse.

A crack that opens in the cold and closes in the warm is normal. One that keeps
opening after temperature is accounted for is not. So the model is
    opening = a + b * day + c * (temperature - mean)
and the verdict rests on b and its uncertainty, never on one day against another.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

MIN_DAYS = 5
GROWTH_MM_PER_DAY = 0.010  # slower than this over a month is not called growth
SEEN_MM = 0.2  # an opening smaller than this is treated as no crack

# Damage categories by crack width, after BRE Digest 251 (upper limits in mm).
CATEGORIES = [(0.1, "negligible"), (1.0, "very slight"), (5.0, "slight"),
              (15.0, "moderate"), (25.0, "severe"), (float("inf"), "very severe")]


@dataclass
class Verdict:
    status: str  # no_crack, watching, stable, breathing, growing, accelerating
    severity: str  # info, warning, critical
    category: str
    width_mm: float
    rate_mm_per_day: float
    rate_low: float  # 95% interval
    rate_high: float
    temp_mm_per_c: float
    first_seen_day: int | None
    days_to_next_category: int | None
    summary: str

    def as_dict(self) -> dict:
        return asdict(self)


def category(width: float) -> tuple[str, float]:
    for limit, name in CATEGORIES:
        if width <= limit:
            return name, limit
    raise AssertionError


def _fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least squares with standard errors."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = len(y) - X.shape[1]
    var = max(float(((y - X @ beta) ** 2).sum()) / dof, 0.01**2)  # 0.01 mm noise floor
    return beta, np.sqrt(np.diag(np.linalg.pinv(X.T @ X)) * var)


def assess(days: list[int], widths: list[float], temps: list[float]) -> Verdict:
    d, w, T = (np.asarray(v, float) for v in (days, widths, temps))
    if len(w) == 0 or (w[-3:] < SEEN_MM).all():
        return Verdict("no_crack", "info", "negligible", 0.0, 0, 0, 0, 0, None, None, "No crack found.")
    seen = w >= SEEN_MM
    # Start after the last crack-free day, so a new crack is judged on its own life.
    gaps = np.nonzero(~seen)[0]
    start = gaps[-1] + 1 if len(gaps) and gaps[-1] + 1 < len(w) else 0
    d, w, T = d[start:], w[start:], T[start:]
    first, is_new = int(d[0]), start > 0
    name, limit = category(w[-1])
    if len(w) < MIN_DAYS:
        status = "New crack" if is_new else "Crack"
        return Verdict("watching", "warning" if is_new else "info", name, float(w[-1]), 0, 0, 0, 0, first,
                       None, f"{status} first seen on day {first}. Collecting data before judging it.")
    t = d - d.mean()
    X = np.stack([np.ones_like(t), t, T - T.mean()], 1)
    beta, se = _fit(X, w)
    q = stats.t.ppf(0.975, len(w) - 3)
    rate, lo, hi = beta[1], beta[1] - q * se[1], beta[1] + q * se[1]
    growing = lo > 0 and rate > GROWTH_MM_PER_DAY
    accelerating, now_rate = False, rate
    if growing and len(w) >= 10:
        b2, s2 = _fit(np.column_stack([X, t**2]), w)
        q2 = stats.t.ppf(0.975, len(w) - 4)
        end_rate = b2[1] + 2 * b2[3] * t[-1]
        # Clearly curved, and enough to matter: at least 1.5x the average rate today.
        accelerating = bool(b2[3] - q2 * s2[3] > 0 and end_rate > 1.5 * rate)
        if accelerating:
            now_rate = end_rate
    breathing = not growing and abs(beta[2]) > q * se[2] and abs(beta[2]) * np.ptp(T) > 0.15
    eta = int(np.ceil((limit - w[-1]) / now_rate)) if growing and np.isfinite(limit) else None
    if accelerating:
        status, sev = "accelerating", "critical"
        text = f"Opening faster every day, now {now_rate:.2f} mm/day."
    elif growing:
        status, sev = "growing", "warning"
        text = f"Opening steadily at {rate:.3f} mm/day after removing temperature."
    elif breathing:
        status, sev = "breathing", "info"
        text = f"Moves {abs(beta[2]):.3f} mm per °C with temperature. No lasting growth."
    else:
        status, sev = "stable", "info"
        text = "No measurable growth."
    if is_new and growing:
        text = f"New crack, first seen on day {first}. " + text
    if eta is not None:
        text += f" Reaches {limit:g} mm in about {eta} days at this rate."
    return Verdict(status, sev, name, float(w[-1]), float(now_rate), float(lo), float(hi),
                   float(beta[2]), first, eta, text)


def naive_alarm(widths: list[float], jump_mm: float = 0.2) -> bool:
    """The obvious alternative: alarm if today is wider than the narrowest day so far."""
    w = [x for x in widths if x >= SEEN_MM]
    return any(x - min(w[: i + 1]) > jump_mm for i, x in enumerate(w))
