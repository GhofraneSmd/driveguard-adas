# DriveGuard

**Camera-based driver drowsiness monitoring coupled with a drowsiness-aware Adaptive Cruise Control (ACC).**

DriveGuard watches the driver through an ordinary webcam, estimates fatigue in real time from eye, mouth and head
behaviour, and feeds the resulting alert level into a longitudinal controller that slows the vehicle, increases the
following distance and, if the driver stops responding, brings the car to a controlled stop with hazard lights on.

[![CI](https://github.com/GhofraneSmd/driveguard-adas/actions/workflows/ci.yml/badge.svg)](https://github.com/GhofraneSmd/driveguard-adas/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

![Simulation of a drive ending in a micro-sleep](docs/simulation.png)

*Closed-loop simulation (`driveguard simulate`): fatigue builds up, a 6 s micro-sleep escalates to CRITICAL, the
ACC performs a minimal-risk stop, and driving resumes after the driver recovers and acknowledges.*

---

## Features

| Area | What it does |
|---|---|
| **Perception** | MediaPipe Face Landmarker (478 points) + 3D head pose from the facial transformation matrix |
| **Per-driver calibration** | Learns each driver's open-eye EAR and neutral head pitch during the first 5 s, so the eye-closed threshold adapts to the person instead of a one-size-fits-all constant |
| **Fatigue indicators** | Eye-closure duration, **PERCLOS** (60 s, time-weighted), blink rate, micro-sleeps, yawns (MAR), head nodding, looking away / face lost |
| **Alert logic** | Indicators fused into a 0-100 fatigue score; four levels (NORMAL, WARNING, DROWSY, CRITICAL) with **hysteresis** - instant escalation, gradual one-level-at-a-time recovery |
| **Adaptive cruise control** | Constant time-gap policy with a simulated radar target; speed and gap terms combined conservatively (min) and bounded by comfort limits |
| **Driver-state supervision** | WARNING â†’ -10 % speed Â· DROWSY â†’ speed cap and longer time gap Â· CRITICAL â†’ countdown, then **Minimal Risk Maneuver** (controlled stop, hazards, latched until the driver recovers *and* acknowledges) |
| **HMI** | On-screen HUD, escalating audio alerts (non-blocking), keyboard acknowledgement |
| **Engineering** | Typed & validated YAML config, CSV telemetry, deterministic simulation, unit + end-to-end tests, GitHub Actions CI |

## Architecture

```mermaid
flowchart LR
    CAM[Camera frame] --> FL[Face Landmarker<br/>MediaPipe]
    FL --> FE[Feature extraction<br/>EAR Â· MAR Â· head pose]
    FE --> CAL[Driver calibration]
    CAL --> FM
    FE --> FM[Fatigue monitor<br/>PERCLOS Â· micro-sleeps Â· yawns Â· nods]
    FM -->|score + alert level| SUP[ACC supervisor]
    RAD[Radar track<br/>simulated] --> ACC
    SUP --> ACC[Longitudinal control<br/>time-gap policy]
    ACC -->|accel command| VEH[Vehicle model]
    VEH -->|speed| ACC
    FM --> HMI[HUD + audio alerts]
    ACC --> HMI
```

```
src/driveguard/
â”œâ”€â”€ perception/     face landmarks (MediaPipe), EAR / MAR / head-pose features
â”œâ”€â”€ monitoring/     calibration, fatigue indicators, score and alert levels
â”œâ”€â”€ control/        drowsiness-aware ACC, vehicle and lead-vehicle models
â”œâ”€â”€ ui/             OpenCV heads-up display
â”œâ”€â”€ alerts.py       escalating, non-blocking audio alerts
â”œâ”€â”€ simulation.py   camera-free closed-loop scenario + plotting
â”œâ”€â”€ telemetry.py    CSV logging
â”œâ”€â”€ app.py          live camera loop
â””â”€â”€ cli.py          `driveguard run` / `driveguard simulate`
```

The perception, monitoring and control layers are independent and communicate through small immutable data
classes (`FrameFeatures`, `DriverState`, `AccOutput`), so each one can be tested - or replaced - on its own.

## Installation

Requires Python 3.10 - 3.12 (MediaPipe does not yet publish wheels for newer versions) and a webcam for live mode.

```bash
git clone https://github.com/GhofraneSmd/driveguard-adas.git
cd driveguard-adas
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -e ".[vision,plot]"
```

The face-landmark model (~3.6 MB) is downloaded automatically to `models/` on first run.

## Usage

**Live monitoring** (real driver, simulated vehicle and traffic):

```bash
driveguard run                     # default webcam
driveguard run --source 1          # another camera
driveguard run --source drive.mp4  # analyse a recorded video
driveguard run --log --mute        # write CSV telemetry to logs/, no sound
driveguard -c config/default.yaml run
```

Keep your eyes on the screen for the first 5 seconds while the system calibrates.

| Key | Action |
|---|---|
| `space` | acknowledge alert / cancel the auto-stop countdown |
| `+` / `-` | change ACC set speed (5 km/h steps) |
| `c` | recalibrate |
| `q` / `Esc` | quit |

**Simulation** (no camera needed):

```bash
driveguard simulate                                  # event timeline in the terminal
driveguard simulate --plot docs/simulation.png --csv trace.csv
```

## How it works

### Eye Aspect Ratio (EAR)

With the six eye landmarks *p1â€¦p6* (corners *p1, p4*; lids *p2, p3, p5, p6*):

$$\mathrm{EAR} = \frac{\lVert p_2 - p_6\rVert + \lVert p_3 - p_5\rVert}{2\,\lVert p_1 - p_4\rVert}$$

EAR is roughly constant while the eye is open and falls towards zero when it closes. Landmarks are converted to
pixels before the ratio is computed, so the image aspect ratio does not bias the value. The eye is considered
closed when `EAR < baseline Ã— 0.70`, where `baseline` is the driver's calibrated median open-eye EAR.

### PERCLOS

The proportion of time the eyes are closed over a sliding 60 s window, weighted by frame duration so that it does
not depend on the frame rate. PERCLOS is the most widely validated single measure of drowsiness; values above
~15 % are associated with significant impairment.

### Fatigue score and alert levels

| Contribution | Points |
|---|---|
| Ongoing eye closure | up to 30 below 1 s, 60-80 for a micro-sleep (1-2 s), **100** at â‰¥ 2 s |
| PERCLOS | 0 at 5 %, linear to 50 at 30 % |
| Micro-sleeps in window | 15 each (max 30) |
| Yawns in last 5 min | 8 each (max 24) |
| Head nodding | 15 while nodding + 10 per recent nod (max 20) |
| Looking away / face lost | 35 / 40 |

| Level | Enter | Exit (held 4 s) | System response |
|---|---|---|---|
| NORMAL | - | - | normal ACC |
| WARNING | â‰¥ 30 | < 20 | short beep, set speed Ã— 0.9 |
| DROWSY | â‰¥ 55 | < 45 | double beep, speed â‰¤ 80 km/h, time gap 2.5 s |
| CRITICAL | â‰¥ 80 | < 65 | continuous alarm, 3 s countdown â†’ Minimal Risk Maneuver |

All thresholds are configurable in [`config/default.yaml`](config/default.yaml).

### Adaptive cruise control

Desired distance follows a constant time-gap policy, `d* = d0 + hÂ·v`. The commanded acceleration is

$$a = \mathrm{clip}\Big(\min\big(k_v (v_{set}-v),\; k_d (d-d^*) + k_r (v_{lead}-v)\big),\; -a_{max},\; a_{max}\Big)$$

so the vehicle always obeys whichever of *keep the speed* and *keep the gap* is more conservative. During a
Minimal Risk Maneuver the controller decelerates at a comfortable 2 m/sÂ² (or harder if the gap requires it) to a
standstill and keeps the hazard lights on until the driver is no longer CRITICAL **and** presses acknowledge.

## Testing

```bash
pip install -e ".[dev]"
pytest            # unit tests + end-to-end closed-loop scenario
ruff check .      # lint
```

The test-suite does not need a camera or MediaPipe, and it runs in CI on Python 3.10, 3.11 and 3.12.

## Limitations

- This is a research / educational prototype, **not a certified safety system**. Do not rely on it while driving.
- Vehicle dynamics and the radar target are simulated; a real integration would read speed and radar from the CAN bus.
- Sunglasses, strong backlight and infrared-only night conditions degrade landmark detection; production driver
  monitoring systems use NIR cameras with active illumination.

## Roadmap

- [ ] NIR camera support and eye-state classification with a small CNN (robust to glasses)
- [ ] Gaze-zone estimation for distraction (mirrors, infotainment, phone)
- [ ] CAN-bus interface (python-can) for real vehicle speed and radar
- [ ] Embedded deployment (Raspberry Pi 5 / Jetson) with TFLite

## References

1. T. SoukupovÃ¡ and J. ÄŒech, *Real-Time Eye Blink Detection using Facial Landmarks*, CVWW 2016.
2. W. W. Wierwille et al., *Research on Vehicle-Based Driver Status/Performance Monitoring* (PERCLOS), NHTSA, 1994.
3. ISO 15622 - *Intelligent transport systems â€” Adaptive cruise control systems*.
4. Euro NCAP, *Assessment Protocol â€” Safety Assist: Driver State Monitoring*.

## License

[MIT](LICENSE)
