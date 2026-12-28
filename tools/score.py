"""Compares a finished run with the true crack sizes painted on the simulated walls.

    python tools/score.py [run folder]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from telltale import mission, panel  # noqa: E402
from telltale.scenario import SITES  # noqa: E402

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/local")
records = mission.load(run)
width_err, length_err, missed, false, unread, px = [], [], 0, 0, 0, []
for site in SITES:
    for rec in records:
        row = next(r for r in rec["sites"] if r["site"] == site.id)
        true = panel.truth(site, rec["day"])
        if not row["readable"]:
            unread += 1
            continue
        px.append(row["mm_per_px"])
        if true.width_mm and row["width_mm"]:
            width_err.append(row["width_mm"] - true.width_mm)
            length_err.append(row["length_mm"] / true.length_mm - 1)
        missed += bool(true.width_mm and not row["width_mm"])
        false += bool(row["width_mm"] and not true.width_mm)
w, n = np.array(width_err), len(records) * len(SITES)
print(f"{len(records)} days, {n} site visits, {unread} unreadable, camera {np.mean(px):.2f} mm per pixel")
print(f"cracks measured {len(w)}, missed {missed}, false {false}")
print(f"opening: mean error {np.abs(w).mean():.3f} mm, bias {w.mean():+.3f}, "
      f"day-to-day scatter {w.std():.3f}, worst {np.abs(w).max():.3f}")
print(f"length:  mean error {100 * np.abs(length_err).mean():.1f} %")
print(f"\n{'site':18} {'truth':13} {'verdict':13} {'alarm day':>9}  simple rule")
for r in mission.summary(records):
    day = "-" if r["first_alarm_day"] is None else r["first_alarm_day"]
    print(f"{r['site']} {r['name']:15} {r['truth']:13} {r['status']:13} {day!s:>9}  "
          f"{'alarm' if r['naive_alarm'] else '-'}")
