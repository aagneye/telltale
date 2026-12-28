"""Cyberwave backend, checked offline with a stand-in client."""
from unittest.mock import MagicMock

import pytest

from telltale import sim_cyberwave as cloud


def test_simulation_that_never_comes_up_is_stopped(monkeypatch):
    client = MagicMock()
    client.twin.return_value.get_pose.return_value = None  # running, but silent
    monkeypatch.setattr(cloud, "_client", lambda *_: client)
    clock = iter(range(0, 10_000, 10))
    monkeypatch.setattr(cloud.time, "time", lambda: next(clock))
    monkeypatch.setattr(cloud.time, "sleep", lambda _: None)
    with pytest.raises(TimeoutError):
        cloud.CyberwaveRobot({"environment": "e", "rover": "r", "camera": "c"}, 58.72)
    client.environments.simulations.get_active.return_value.stop.assert_called_once()
