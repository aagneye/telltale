"""Films one patrol in Cyberwave's cloud simulation, for the demo video. Uses credits.

    python tools/film_cyberwave.py build    # a copy of the scene with extra cameras, then a free check
    python tools/film_cyberwave.py film     # about 3 minutes of simulation

The copy keeps the extra cameras away from the environment the measurements come from.
Needs the video extras: pip install "aiortc<1.17" "av<17"
Raw streams and a log of what the rover was doing go to runs/film/.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from telltale import sim_cyberwave as cloud  # noqa: E402
from telltale.patrol import Patrol  # noqa: E402

OUT = Path("runs/film")
DAY = 20
# name: position, yaw and downward pitch in degrees
VIEWS = {"corridor": ((-1.0, 0.0, 1.25), 0, 24), "side": ((1.75, -0.55, 0.85), 52, 22),
         "back": ((3.85, 0.55, 0.85), 232, 22)}
cloud.STATE = Path("runs/cyberwave_film.json")


def _quat(yaw: float, pitch: float) -> list[float]:
    """x, y, z, w for a turn to `yaw`, then a tilt down by `pitch`."""
    a, b = math.radians(yaw) / 2, math.radians(pitch) / 2
    return [-math.sin(a) * math.sin(b), math.cos(a) * math.sin(b), math.sin(a) * math.cos(b),
            math.cos(a) * math.cos(b)]


def build() -> None:
    cw = cloud._client()
    if not cloud.STATE.exists():
        project = next(p for p in cw.projects.list() if p.name == "Telltale")
        env = cw.environments.create(name="Telltale film set", project_id=project.uuid,
                                     description="Copy of the corridor with film cameras")
        cloud._save({"environment": str(env.uuid), "panels": {}})
    scene = cloud.build(DAY)
    views = scene.setdefault("views", {})
    for name, (at, yaw, pitch) in VIEWS.items():
        if name not in views:
            views[name] = str(cw.twin(cloud.CAMERA, environment_id=scene["environment"],
                                      name=f"Film camera, {name}").uuid)
            cloud._save(scene)
        cam = cw.twin(twin_id=views[name])
        cam.edit_position(x=at[0], y=at[1], z=at[2] - 0.018)  # the lens sits a little above the origin
        cam.edit_rotation(quaternion=_quat(yaw, pitch))
    cloud._save(scene)
    print(json.dumps(cloud.check(Path("runs/film_check")), indent=1))


def _stream(camera):
    """Video links sometimes get no answer on the first try."""
    for attempt in range(4):
        try:
            return camera.get_video(timeout=12)
        except TimeoutError:
            if attempt == 3:
                raise


def film() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scene = cloud.load_scene()
    robot = cloud.CyberwaveRobot(scene, scene["fovy"], minutes=8)
    stop, streams, workers = threading.Event(), {}, []
    try:
        for name, twin in {**scene["views"], "inspect": scene["camera"]}.items():
            streams[name] = _stream(robot.cw.twin(twin_id=twin).camera)
        start, events, still = time.time(), [], {}

        def record(name: str) -> None:
            """The stream repeats or skips frames, so sample it at a steady 15 a second."""
            writer, n, last, changed = None, 0, None, time.time()
            while not stop.is_set():
                frame = streams[name].get_frame()
                if frame is not None:
                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(str(OUT / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
                        events.append({"t": time.time() - start, "stream": name, "size": [w, h]})
                        n = int((time.time() - start) * 15)
                    writer.write(frame)
                    small = frame[::8, ::8].astype(int)
                    if last is None or abs(small - last).max() > 6:
                        last, changed = small, time.time()
                    still[name] = max(still.get(name, 0), time.time() - changed)
                n += 1
                time.sleep(max(0.0, start + n / 15 - time.time()))
            if writer is not None:
                writer.release()

        workers = [threading.Thread(target=record, args=(name,)) for name in streams]
        for w in workers:
            w.start()
        say = robot.note

        def note(text: str) -> None:
            events.append({"t": time.time() - start, "note": text})
            say(text)

        robot.note = note
        time.sleep(3)
        Patrol(robot).run()
        time.sleep(1)
        (OUT / "events.json").write_text(json.dumps(events, indent=1))
        # The inspection camera moves with the rover, so a long still there means a frozen stream.
        print("longest still picture, s:", {k: round(v, 1) for k, v in still.items()})
    finally:
        stop.set()
        for w in workers:
            w.join()
        for s in streams.values():
            s.stop()
        robot.close()


if __name__ == "__main__":
    {"build": build, "film": film}[sys.argv[1]]()
