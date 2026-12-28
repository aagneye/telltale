"""Runs patrol days, stores what the rover saw, and turns the history into verdicts."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .patrol import Patrol, Robot, Visit
from .scenario import SITES, temperature
from .trend import Verdict, assess, naive_alarm


def save_day(run: Path, day: int, visits: list[Visit], backend: str, seconds: float) -> dict:
    folder = run / f"day_{day:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in visits:
        m = v.measurement
        if v.photo is not None:
            cv2.imwrite(str(folder / f"{v.site.id}_photo.jpg"), v.photo, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if m is not None:
            cv2.imwrite(str(folder / f"{v.site.id}.jpg"), m.rectified, [cv2.IMWRITE_JPEG_QUALITY, 88])
        rows.append({
            "site": v.site.id,
            "readable": m is not None,
            "width_mm": None if m is None else round(m.width_mm, 3),
            "length_mm": None if m is None else round(m.length_mm, 1),
            "mm_per_px": None if m is None else round(m.mm_per_px, 3),
            "drift_m": round(v.drift_m, 3),
        })
    record = {"day": day, "temp_c": temperature(day), "backend": backend,
              "seconds": round(seconds, 1), "sites": rows}
    (folder / "day.json").write_text(json.dumps(record, indent=1))
    return record


def patrol_day(run: Path, day: int, robot: Robot, backend: str) -> dict:
    start = time.time()
    return save_day(run, day, Patrol(robot).run(), backend, time.time() - start)


def _local_day(args: tuple[str, int]) -> dict:
    from .sim_local import LocalRobot

    run, day = args
    cv2.setNumThreads(2)
    robot = LocalRobot(day)
    try:
        return patrol_day(Path(run), day, robot, "local")
    finally:
        robot.close()


def _workers() -> int:
    """As many as fit: about 1.2 GB each, leaving 2 GB for everything else."""
    import psutil

    free_gb = psutil.virtual_memory().available / 2**30
    return max(1, min(6, (os.cpu_count() or 2) // 2, int((free_gb - 2) / 1.2)))


def run_local(run: Path, days: int, workers: int | None = None) -> None:
    """Days do not depend on each other, so they run side by side. Finished days are kept."""
    todo = [d for d in range(days) if not (run / f"day_{d:02d}" / "day.json").exists()]
    if not todo:
        return
    with ProcessPoolExecutor(workers or _workers()) as pool:
        for rec in pool.map(_local_day, [(str(run), d) for d in todo]):
            found = [f"{r['site']} {r['width_mm']}" for r in rec["sites"] if r["width_mm"]]
            print(f"day {rec['day']:2d}  {rec['temp_c']:5.1f} °C  " + "  ".join(found), flush=True)


def load(run: Path) -> list[dict]:
    return sorted((json.loads(p.read_text()) for p in run.glob("day_*/day.json")),
                  key=lambda r: r["day"])


def history(records: list[dict], site_id: str, until: int | None = None):
    days, widths, lengths, temps = [], [], [], []
    for rec in records:
        if until is not None and rec["day"] > until:
            break
        row = next(r for r in rec["sites"] if r["site"] == site_id)
        if row["readable"]:
            days.append(rec["day"])
            widths.append(row["width_mm"])
            lengths.append(row["length_mm"])
            temps.append(rec["temp_c"])
    return days, widths, lengths, temps


def verdict(records: list[dict], site_id: str, until: int | None = None) -> Verdict:
    d, w, _, t = history(records, site_id, until)
    return assess(d, w, t)


def summary(records: list[dict]) -> list[dict]:
    """Per site: today's verdict, the first day it raised an alarm, and the naive rule's answer."""
    out = []
    for s in SITES:
        alarm = next((r["day"] for r in records
                      if verdict(records, s.id, r["day"]).severity != "info"), None)
        out.append({"site": s.id, "name": s.name, "truth": s.truth, "first_alarm_day": alarm,
                    "naive_alarm": naive_alarm(history(records, s.id)[1]),
                    **verdict(records, s.id).as_dict()})
    return out
