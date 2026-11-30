"""Command-line interface: ``driveguard run`` and ``driveguard simulate``."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace

from driveguard import __version__
from driveguard.config import ConfigError, load_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="driveguard",
        description="Driver drowsiness monitoring with drowsiness-aware adaptive cruise control.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-c", "--config", help="YAML config file (defaults are used for missing keys)")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="live monitoring from a webcam or video file")
    run.add_argument("--source", help="camera index (0, 1, ...) or path to a video file")
    run.add_argument("--log", action="store_true", help="write CSV telemetry to logs/")
    run.add_argument("--mute", action="store_true", help="disable audio alerts")
    run.add_argument("--headless", action="store_true", help="no window (e.g. for batch video analysis)")

    sim = sub.add_parser("simulate", help="camera-free closed-loop scenario (micro-sleep -> safe stop)")
    sim.add_argument("--duration", type=float, default=150.0, help="seconds to simulate (default 150)")
    sim.add_argument("--seed", type=int, default=7)
    sim.add_argument("--csv", help="save the full trace to this CSV file")
    sim.add_argument("--plot", help="save a figure (PNG) of the run; needs matplotlib")
    return parser


def _cmd_simulate(args: argparse.Namespace, config) -> int:
    from driveguard.simulation import plot_simulation, run_simulation
    from driveguard.telemetry import write_csv

    records = run_simulation(config, duration_s=args.duration, seed=args.seed)
    print(f"{'time':>7}  {'level':<9} {'score':>5}  {'speed':>6}  {'mode':<12} event")
    for r in records:
        if r.events:
            print(f"{r.t:6.1f}s  {r.level:<9} {r.score:5.1f}  {r.speed_kmh:5.1f}  {r.mode:<12} {r.events}")
    worst = max(records, key=lambda r: r.score)
    stopped = next((r for r in records if r.mode == "STOPPED"), None)
    print()
    print(f"Peak fatigue score {worst.score:.0f} at {worst.t:.1f}s")
    if stopped:
        print(f"Vehicle brought to a controlled stop at {stopped.t:.1f}s")
    if args.csv:
        write_csv([r.as_row() for r in records], args.csv)
        print(f"Trace written to {args.csv}")
    if args.plot:
        plot_simulation(records, args.plot)
        print(f"Figure written to {args.plot}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        logging.error("%s", exc)
        return 2

    if args.command == "simulate":
        return _cmd_simulate(args, config)

    if args.source is not None:
        config = replace(config, camera=replace(config.camera, source=args.source))
    if args.mute:
        config = replace(config, alerts=replace(config.alerts, audio=False))
    if args.log:
        config = replace(config, telemetry=replace(config.telemetry, enabled=True))
    from driveguard.app import run_camera

    return run_camera(config, show=not args.headless)
