"""Cuts the demo video: captioned and silent, ready for a voice-over.

    python tools/make_video.py                       # Cyberwave run, footage from film_cyberwave.py
    python tools/make_video.py --run runs/local      # the same cut from the local simulator
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from telltale import mission  # noqa: E402
from telltale.patrol import Patrol  # noqa: E402
from telltale.scenario import SITES  # noqa: E402
from telltale.sim_local import LocalRobot  # noqa: E402

W, H, FPS = 1280, 720, 30
INK, SOFT, PAGE = (239, 239, 239), (162, 165, 165), (16, 18, 18)
BLUE, AMBER, RED = (51, 140, 237), (251, 179, 21), (220, 60, 61)
STATUS = {"no_crack": "No crack", "watching": "Watching", "stable": "Stable",
          "breathing": "Moves with temperature", "growing": "Growing", "accelerating": "Accelerating"}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = ["segoeuib.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


class Clip:
    """Streams RGB frames into an H.264 file."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

    def add(self, img: Image.Image, seconds: float = 1 / FPS) -> None:
        raw = np.asarray(img.convert("RGB")).tobytes()
        for _ in range(max(1, round(seconds * FPS))):
            self.p.stdin.write(raw)

    def close(self) -> None:
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError(f"ffmpeg failed on {self.path}")


def caption(img: Image.Image, text: str, sub: str = "") -> None:
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, H - (92 if sub else 64), W, H], fill=(*PAGE, 225))
    d.text((32, H - (82 if sub else 52)), text, font=font(27, True), fill=INK)
    if sub:
        d.text((32, H - 42), sub, font=font(20), fill=SOFT)


def card(clip: Clip, lines: list[tuple[str, int, tuple]], seconds: float) -> None:
    img = Image.new("RGB", (W, H), PAGE)
    d = ImageDraw.Draw(img)
    y = (H - sum(size * 1.5 for _, size, _ in lines)) / 2
    for text, size, colour in lines:
        d.text((96, y), text, font=font(size, size > 30), fill=colour)
        y += size * 1.5
    clip.add(img, seconds)


def patrol_clip(path: Path, day: int) -> None:
    """Follow the rover for a day, with its inspection camera inset."""
    clip = Clip(path)
    state = {"clock": 0.0, "next": 0.0, "note": f"Day {day}: leaving the dock", "sub": "Local MuJoCo simulation"}
    speed = 3.0  # play driving at 3x

    def frame(robot: LocalRobot, seconds: float) -> None:
        state["clock"] += seconds
        while state["next"] <= state["clock"]:
            state["next"] += speed / FPS
            # The follow camera would swing through the walls while the rover turns.
            along = abs(math.sin(robot.true[2])) < 0.2
            img = Image.fromarray(robot.render("follow" if along else "overview"))
            eye = Image.fromarray(robot.render("inspect")).resize((416, 234))
            img.paste(Image.new("RGB", (424, 242), INK), (W - 444, 20))
            img.paste(eye, (W - 440, 24))
            caption(img, state["note"], state["sub"])
            clip.add(img)

    class Filmed(LocalRobot):
        def note(self, text: str) -> None:
            super().note(text)
            state["note"] = text
            img = Image.fromarray(self.render("inspect"))
            caption(img, text, "What the inspection camera sees. Markers give scale, brightness and site name.")
            clip.add(img, 1.6)

    robot = Filmed(day, on_step=frame)
    try:
        Patrol(robot).run()
    finally:
        robot.close()
        clip.close()


def cloud_patrol_clip(path: Path, film: Path) -> None:
    """The patrol filmed in Cyberwave, with the inspection camera inset."""
    fps, speed = 15, 2
    events = json.loads((film / "events.json").read_text())
    offset = {e["stream"]: e["t"] for e in events if "stream" in e}
    notes = [e for e in events if "note" in e]
    streams = {n: cv2.VideoCapture(str(film / f"{n}.mp4")) for n in ("corridor", "side", "back", "inspect")}
    done = [e["t"] for e in notes]  # when each site was measured
    clip, reading, k, last = Clip(path), "", 0, {}
    sub = f"Cyberwave cloud simulation, UGV Beast, {speed}x speed"
    while True:
        t = max(offset.values()) + k / fps
        for name, video in streams.items():
            while video.get(cv2.CAP_PROP_POS_FRAMES) <= (t - offset[name]) * fps:
                ok, frame = video.read()
                if not ok:
                    clip.close()
                    return
                last[name] = frame
        k += 1
        frames = {n: Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for n, f in last.items()}
        if notes and t >= notes[0]["t"]:
            reading = notes.pop(0)["note"]
            img = frames["inspect"].resize((W, H), Image.LANCZOS)
            caption(img, reading, "What the inspection camera sees. Markers give scale, brightness and site name.")
            clip.add(img, 1.6)
        view = ("side" if done[0] + 3 < t < done[2] + 1 else "back" if done[3] < t < done[5] + 1 else "corridor")
        img = frames[view].resize((W, H), Image.LANCZOS)
        img.paste(Image.new("RGB", (424, 242), INK), (W - 444, 20))
        img.paste(frames["inspect"].resize((416, 234), Image.LANCZOS), (W - 440, 24))
        heading = "Next stop: " + notes[0]["note"].split(":")[0] if notes else "Round finished, back to the dock"
        caption(img, heading, sub + (f".  Last reading: {reading}" if reading else ""))
        clip.add(img, 1 / (fps * speed))


def month_clip(path: Path, run: Path, site_id: str, title: str) -> None:
    """One site through every day: straightened photo beside its growing chart."""
    records = mission.load(run)
    days, widths, _, temps = mission.history(records, site_id)
    clip, top = Clip(path), max(1.0, math.ceil(max(widths) * 1.1 * 2) / 2)
    x0, x1, y0, y1 = 780, 1230, 510, 210
    for i, day in enumerate(days):
        v = mission.verdict(records, site_id, day)
        img = Image.new("RGB", (W, H), PAGE)
        d = ImageDraw.Draw(img)
        d.text((32, 26), title, font=font(32, True), fill=INK)
        d.text((32, 70), f"Day {day}, wall at {temps[i]:.1f} °C", font=font(22), fill=SOFT)
        photo = cv2.imread(str(run / f"day_{day:02d}" / f"{site_id}.jpg"))
        img.paste(Image.fromarray(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)).resize((686, 490)), (32, 120))
        d.text((x0 - 30, 112), f"{widths[i]:.2f} mm", font=font(46, True), fill=INK)
        for k in range(int(top) + 1):
            y = y0 + (y1 - y0) * k / top
            d.line([(x0, y), (x1, y)], fill=(50, 53, 53))
            d.text((x0 - 12, y), str(k), font=font(17), fill=SOFT, anchor="rm")
        d.text((x0, y0 + 10), "day 0", font=font(17), fill=SOFT)
        d.text((x1, y0 + 10), f"day {days[-1]}", font=font(17), fill=SOFT, anchor="ra")
        d.text((x0 - 30, 182), "opening, mm", font=font(17), fill=SOFT)
        pts = [(x0 + (x1 - x0) * j / (len(days) - 1), y0 + (y1 - y0) * widths[j] / top) for j in range(i + 1)]
        if len(pts) > 1:
            d.line(pts, fill=BLUE, width=4, joint="curve")
        px, py = pts[-1]
        d.ellipse([px - 7, py - 7, px + 7, py + 7], fill=BLUE, outline=PAGE, width=2)
        colour = {"critical": RED, "warning": AMBER}.get(v.severity, SOFT)
        d.rounded_rectangle([x0 - 30, 560, x0 - 14, 576], 3, fill=colour)
        d.text((x0 - 4, 554), STATUS[v.status], font=font(24, True), fill=INK)
        words, line, y = v.summary.split(), "", 592
        for word in words + [None]:
            if word is None or d.textlength(f"{line} {word}", font=font(18)) > 480:
                d.text((x0 - 30, y), line.strip(), font=font(18), fill=SOFT)
                line, y = "", y + 25
            line += f" {word}"
        clip.add(img, 2.5 if i == len(days) - 1 else 0.24)
    clip.close()


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--run", type=Path, default=Path("runs/cyberwave"))
    a.add_argument("--out", type=Path, default=Path("runs/video"))
    a.add_argument("--film", type=Path, default=Path("runs/film"))
    a = a.parse_args()
    records = mission.load(a.run)
    if not records:
        raise SystemExit(f"No patrols in {a.run}")
    cloud = records[0]["backend"] == "cyberwave"
    parts = [a.out / f"{n}.mp4" for n in ("1_title", "2_patrol", "3_growing", "4_breathing", "5_critical", "6_end")]
    title = Clip(parts[0])
    card(title, [("Telltale", 64, INK), ("A rover that measures building cracks every day,", 28, SOFT),
                 ("and says which ones are getting worse.", 28, SOFT)], 4)
    title.close()
    cloud_patrol_clip(parts[1], a.film) if cloud else patrol_clip(parts[1], day=20)
    month_clip(parts[2], a.run, "S2", "Doorway head: slow, steady growth")
    month_clip(parts[3], a.run, "S3", "Column base: moves with temperature, not damage")
    month_clip(parts[4], a.run, "S4", "Slab edge: opening faster every day")
    rows = mission.summary(mission.load(a.run))
    alarms = [r for r in rows if r["severity"] != "info"]
    false = [r for r in alarms if r["truth"] in ("stable", "breathing", "no_crack")]
    naive = [r for r in rows if r["naive_alarm"] and r["truth"] in ("stable", "breathing", "no_crack")]
    end = Clip(parts[5])
    card(end, [(f"{len(rows)} sites, {len(records)} simulated days" + (" on Cyberwave" if cloud else ""), 40, INK),
               (f"{len(alarms)} real problems flagged, {len(false)} false alarms", 28, INK),
               (f"A simple \"wider than before\" rule: {len(naive)} false alarm"
                + ("" if len(naive) == 1 else "s"), 28, SOFT)], 5)
    end.close()
    listing = a.out / "parts.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in parts))
    cut = a.out / ("telltale.mp4" if cloud else "telltale_local.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-i", str(listing), "-c", "copy",
                    str(cut)], check=True)
    print(cut)


if __name__ == "__main__":
    main()
