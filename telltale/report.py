"""Builds the inspection report: one HTML page with a day slider over the whole run."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from . import mission, panel
from .scenario import SITES

TEMPLATE = Path(__file__).with_name("report.html")
ORDER = {"critical": 0, "warning": 1, "info": 2}


def build(run: Path) -> Path:
    records = mission.load(run)
    if not records:
        raise SystemExit(f"No patrol days in {run}. Run a mission first.")
    out = run / "report"
    (out / "img").mkdir(parents=True, exist_ok=True)
    days = [r["day"] for r in records]
    sites = []
    for site, row in zip(SITES, mission.summary(records)):
        series = []
        for rec in records:
            seen = next(r for r in rec["sites"] if r["site"] == site.id)
            src, name = run / f"day_{rec['day']:02d}" / f"{site.id}.jpg", f"{site.id}_{rec['day']:02d}.jpg"
            if src.exists() and not (out / "img" / name).exists():
                small = cv2.resize(cv2.imread(str(src)), (840, 600), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out / "img" / name), small, [cv2.IMWRITE_JPEG_QUALITY, 80])
            v = mission.verdict(records, site.id, rec["day"])
            series.append({"width": seen["width_mm"], "length": seen["length_mm"],
                           "truth": round(panel.truth(site, rec["day"]).width_mm, 3),
                           "status": v.status, "severity": v.severity, "summary": v.summary,
                           "category": v.category, "img": f"img/{name}" if src.exists() else None})
        sites.append({"id": site.id, "name": site.name, "severity": row["severity"],
                      "alarm": row["first_alarm_day"], "series": series})
    sites.sort(key=lambda s: (ORDER[s["severity"]], s["id"]))
    data = {"days": days, "temps": [r["temp_c"] for r in records], "sites": sites,
            "backend": records[-1]["backend"]}
    page = TEMPLATE.read_text(encoding="utf8").replace("/*DATA*/null", json.dumps(data))
    (out / "index.html").write_text(page, encoding="utf8")
    return out / "index.html"
