"""Command line: python -m telltale <command>."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import mission
from .scenario import N_DAYS, SITES


def _print_summary(run: Path) -> None:
    print(f"\n{'site':20} {'verdict':13} {'opening':>8}  {'first alarm':11}  what it means")
    for r in mission.summary(mission.load(run)):
        alarm = "-" if r["first_alarm_day"] is None else f"day {r['first_alarm_day']}"
        print(f"{r['site']} {r['name']:17} {r['status']:13} {r['width_mm']:5.2f} mm  {alarm:11}  {r['summary']}")


def local(a) -> None:
    mission.run_local(a.run or Path("runs/local"), a.days)
    report(a)


def report(a) -> None:
    from .report import build

    run = a.run or Path("runs/local")
    page = build(run)
    _print_summary(run)
    print(f"\nReport: {page}")


def cloud_build(a) -> None:
    from . import sim_cyberwave as cloud

    scene = cloud.build()
    print("Scene ready. Environment:", scene["environment"])


def cloud_check(a) -> None:
    from . import sim_cyberwave as cloud

    print(json.dumps(cloud.check(), indent=1))


def cloud_run(a) -> None:
    """Patrol on Cyberwave's cloud simulation, one simulation run per day."""
    from . import sim_cyberwave as cloud

    run, scene = a.run or Path("runs/cyberwave"), cloud.load_scene()
    if "fovy" not in scene:
        raise SystemExit("Run cloud-check first.")
    told_file = run / "alerts.json"  # what has been raised, so a resumed run does not repeat it
    told: dict[str, str] = json.loads(told_file.read_text()) if told_file.exists() else {}

    def patrol(day: int) -> None:
        cloud.set_day(cloud._client(scene["environment"]), scene, day)
        print(f"day {day}: starting simulation", flush=True)
        robot = cloud.CyberwaveRobot(scene, scene["fovy"])
        try:
            record = mission.patrol_day(run, day, robot, "cyberwave")
            records = mission.load(run)
            for site, row in zip(SITES, record["sites"]):
                if row["readable"]:
                    robot.publish(site, row["width_mm"], row["length_mm"])
                v = mission.verdict(records, site.id)
                if v.severity != "info" and told.get(site.id) != v.status:
                    robot.raise_alert(site, v)
                    told[site.id] = v.status
                    told_file.write_text(json.dumps(told))
                    print(f"  ALERT {site.id}: {v.status} ({v.severity})", flush=True)
        finally:
            robot.close()

    for day in range(0, a.days, a.every):
        for attempt in range(3):
            if (run / f"day_{day:02d}" / "day.json").exists():
                break
            try:
                patrol(day)
            except Exception as e:  # a dropped connection, or a simulation that never came up
                if attempt == 2:
                    raise
                print(f"day {day}: {type(e).__name__}: {e}. Trying again.", flush=True)
                time.sleep(15)
    a.run = run
    report(a)


def main() -> None:
    p = argparse.ArgumentParser(prog="telltale", description=__doc__)
    sub = p.add_subparsers(required=True)
    for name, fn, text in (
            ("local", local, "patrol every day in the local simulator, then build the report"),
            ("report", report, "rebuild the report for a finished run"),
            ("cloud-build", cloud_build, "create the scene in your Cyberwave workspace"),
            ("cloud-check", cloud_check, "export that scene and test-read every site here (free)"),
            ("cloud-run", cloud_run, "patrol in Cyberwave's cloud simulation (uses credits)")):
        c = sub.add_parser(name, help=text)
        c.add_argument("--days", type=int, default=N_DAYS)
        c.add_argument("--every", type=int, default=1, help="cloud-run: patrol every Nth day")
        c.add_argument("--run", type=Path, default=None, help="folder for results")
        c.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
