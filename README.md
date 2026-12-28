# Telltale

A rover that measures building cracks every day and says which ones are getting worse.

Engineers glue small gauges, called tell-tales, across cracks and send someone back to read them. Telltale
does the round with a rover instead: it drives a corridor, photographs each monitored site, converts the
photo to millimetres, and tracks every crack over weeks.

![Doorway crack on day 0 and day 29](docs/doorway_day0_day29.jpg)

## The problem

Nearly every building has cracks, and most are harmless. The question that matters is whether one is *growing*, and that
is hard to answer by eye:

- The change is too small to see from one day to the next.
- Harmless cracks move too. They open in the cold and close in the warm, so "wider than last week" is a bad alarm.

## What it does

1. **Drives the round.** The rover stops at each site and uses the wall markers to correct its own position. If slip
   leaves it too close to see them, it backs off and looks again.
2. **Measures in millimetres.** Four printed markers around each site act as ruler, grey card and name plate. The photo is
   straightened to a fixed scale, so every day lines up exactly.
3. **Separates growth from weather.** For each crack it fits `opening = a + b × day + c × temperature`. The verdict
   depends on `b` and its 95% interval.
4. **Reports.** On Cyberwave it raises an alert on the rover twin and publishes each reading. It also builds an HTML report
   with a day slider.

![The rover measuring a site in Cyberwave's cloud simulation](docs/cyberwave_patrol.jpg)

## Results on Cyberwave

One patrol a day for 30 simulated days in Cyberwave's cloud MuJoCo simulation, 6 sites. The true sizes are known because the
walls are generated. The 30 days of readings are in `results/cyberwave`; check the figures with
`python tools/score.py results/cyberwave`.

| | Cyberwave | Local simulator |
|---|---|---|
| Site visits with a usable photo | 180 of 180 | 180 of 180 |
| Camera scale | 0.91 mm per pixel | 0.52 mm per pixel |
| Mean opening error | 0.040 mm | 0.053 mm |
| Worst opening error | 0.19 mm | 0.10 mm |
| Mean length error | 7.4% | 4.4% |
| Cracks missed | 1 of 138 readings | 0 of 138 |
| False cracks | 0 | 0 |

| Site | What the wall really does | Verdict on Cyberwave | First alarm | "Wider than before" rule |
|---|---|---|---|---|
| Stair core | constant 0.70 mm | stable | none | quiet |
| Doorway head | grows 0.045 mm/day | growing | day 4 | alarm |
| Column base | moves with temperature only | moves with temperature | none | **false alarm** |
| Slab edge | growth speeds up | accelerating | day 5 | alarm |
| Patched bay | stains, no crack | no crack | none | quiet |
| Service duct | new crack on day 12, grows steadily | **accelerating (overstated)** | day 13 | alarm |

All three growing cracks were flagged, with no false alarms. Two things went wrong, both at the service duct. Its crack starts
0.48 mm wide, about half a pixel in the cloud camera's 640 x 360 frames. It was missed on its first day, and for the next four
days only its widest part was picked up, so it read up to 0.19 mm too wide. That bent the start of the trend, and steady growth
was reported as acceleration. The local simulator's sharper camera got both right.

## How it reads less than a pixel

A 0.7 mm crack is barely more than one pixel wide, so counting dark pixels does not work. Telltale adds up the *darkness* across
the crack instead. Blur spreads that darkness out but does not change its total. Dividing by the black of the printed
markers turns the total into a width.

## Run it

Needs Python 3.10 or newer.

```
git clone https://github.com/aagneye/telltale.git
cd telltale
python -m venv .venv
.venv\Scripts\activate            # Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m telltale local          # 30 days in the local simulator, then the report
python tools/score.py             # compare with the true crack sizes
python -m pytest                  # tests
```

Open `runs/local/report/index.html` to see the report.

### On Cyberwave

Copy `.env.example` to `.env` and paste in your API key.

```
python -m telltale cloud-build    # creates the environment, rover, camera, walls and panels
python -m telltale cloud-check    # exports the scene and test-reads all six sites on your computer, free
python -m telltale cloud-run      # 30 patrols, about 75 minutes and 0.1 credits
python tools/score.py runs/cyberwave
```

An interrupted `cloud-run` continues from the last finished day. Use `--days 1` to try a single patrol.

| Cyberwave feature | Used for |
|---|---|
| `waveshare/ugv-beast` twin | the rover |
| `cyberwave/standard-cam` twin, docked to it | inspection camera |
| Custom GLB assets | wall panels, repainted for each day |
| Cloud MuJoCo simulation | physics and camera frames |
| Locomotion commands and pose | driving |
| Alerts and metrics | reporting growth and daily readings |
| MuJoCo export | checking the scene locally before using credits |
| Live video streams | filming the demo (`tools/film_cyberwave.py`) |

The rover's own camera has a 124° lens, which gives about 2.4 mm per pixel at 30 cm. That is too coarse for cracks, so a
second, narrower camera is docked to its left side, facing the wall.

## Code

| File | |
|---|---|
| `telltale/scenario.py` | the building and how each crack behaves |
| `telltale/panel.py` | paints a wall for a given day, with exact known crack size |
| `telltale/vision.py` | photo to millimetres |
| `telltale/patrol.py` | the round; the same code drives both simulators |
| `telltale/trend.py` | growth or weather |
| `telltale/sim_local.py`, `sim_cyberwave.py` | the two simulators |
| `telltale/report.py` | the report |

## Limits

- Everything here is simulated, including the cracks, their growth and the temperature. The error figures are for these walls,
  not for real concrete.
- The simulated cracks grow faster than most real ones, so that a month shows a clear trend.
- The local simulator moves the rover without full physics, with wheel slip added.
- Each site needs four printed markers. The rover does not search for new cracks elsewhere.
- Openings read about 0.04 mm too wide on average. For cracks wider than a pixel that offset is steady, so it barely affects
  growth. Thinner ones are less reliable, as the service duct shows.
- It assumes the inside of a crack is as dark as the marker ink. Filled or shallow cracks would read too narrow.
- It is a monitoring aid. It does not replace a structural engineer.
