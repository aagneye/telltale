"""Command line: python -m telltale <command>."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import mission
from .scenario import N_DAYS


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


def main() -> None:
    p = argparse.ArgumentParser(prog="telltale", description=__doc__)
    sub = p.add_subparsers(required=True)
    for name, fn, text in (
            ("local", local, "patrol every day in the local simulator, then build the report"),
            ("report", report, "rebuild the report for a finished run"),
            ("cloud-build", cloud_build, "create the scene in your Cyberwave workspace"),
            ("cloud-check", cloud_check, "export that scene and test-read every site here (free)")):
        c = sub.add_parser(name, help=text)
        c.add_argument("--days", type=int, default=N_DAYS)
        c.add_argument("--run", type=Path, default=None, help="folder for results")
        c.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
