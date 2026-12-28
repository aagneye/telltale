"""One full patrol day in the local simulator."""
import math

import pytest

from telltale import panel
from telltale.patrol import DOCK, Patrol
from telltale.scenario import SITES


@pytest.mark.parametrize("day", [16, 17])  # on day 17 slip hides the markers after the U-turn
def test_patrol_reads_every_site_and_returns_to_dock(day):
    from telltale.sim_local import LocalRobot

    robot = LocalRobot(day)
    try:
        visits = Patrol(robot).run()
        assert [v.site.id for v in visits] == ["S1", "S2", "S3", "S4", "S5", "S6"]
        for v in visits:
            assert v.measurement is not None, f"{v.site.id} was not readable"
            assert v.measurement.width_mm == pytest.approx(panel.truth(v.site, day).width_mm, abs=0.12)
        # The real rover, not just its belief, ends up on the dock.
        assert math.hypot(robot.true[0] - DOCK[0], robot.true[1] - DOCK[1]) < 0.10
    finally:
        robot.close()
