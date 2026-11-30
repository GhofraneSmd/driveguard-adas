from pathlib import Path

import pytest

from driveguard.cli import main
from driveguard.config import AppConfig, ConfigError, load_config
from driveguard.simulation import run_simulation

ROOT = Path(__file__).resolve().parents[1]


def test_default_yaml_loads():
    cfg = load_config(ROOT / "config" / "default.yaml")
    assert cfg.acc.set_speed_kmh == 110
    assert cfg.fatigue.critical_enter == 80


def test_partial_yaml_keeps_defaults(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("acc:\n  set_speed_kmh: 90\n")
    cfg = load_config(p)
    assert cfg.acc.set_speed_kmh == 90
    assert cfg.acc.time_gap_s == AppConfig().acc.time_gap_s


@pytest.mark.parametrize(
    "content",
    [
        "acc:\n  speed: 90\n",  # unknown key
        "fatigue:\n  warning_exit: 40\n",  # exit >= enter
        "acc:\n  set_speed_kmh: 500\n",  # out of range
        "acc: 3\n",  # wrong type
    ],
)
def test_invalid_config_rejected(tmp_path, content):
    p = tmp_path / "c.yaml"
    p.write_text(content)
    with pytest.raises(ConfigError):
        load_config(p)


def test_missing_config_file():
    with pytest.raises(ConfigError):
        load_config("does/not/exist.yaml")


@pytest.fixture(scope="module")
def sim():
    return run_simulation(AppConfig())


def test_simulation_scenario_end_to_end(sim):
    levels = [r.level for r in sim]
    events = ";".join(r.events for r in sim)
    assert levels[0] == "NORMAL"
    assert "calibration_complete" in events
    assert "yawn" in events and "head_nod" in events and "microsleep" in events
    # Fatigue builds up gradually before the micro-sleep...
    first_warning = next(r.t for r in sim if r.level == "WARNING")
    first_critical = next(r.t for r in sim if r.level == "CRITICAL")
    assert first_warning < first_critical
    # ...the car is brought to a controlled stop with hazards on...
    microsleep_t = next(r.t for r in sim if "microsleep" in r.events)
    stopped = [r for r in sim if r.mode == "STOPPED"]
    assert stopped and all(r.hazard for r in stopped)
    assert stopped[0].t > microsleep_t - 6.0  # the stop is caused by the micro-sleep episode
    assert stopped[-1].speed_kmh == 0.0  # held at standstill, no creeping
    # ...without ever braking harder than the comfort deceleration during the MRM
    assert min(r.accel for r in sim if r.mode == "MRM") >= -AppConfig().acc.comfort_decel - 1e-9
    # ...and driving resumes after the driver recovers and acknowledges.
    assert sim[-1].mode != "STOPPED" and sim[-1].speed_kmh > 10


def test_simulation_is_deterministic(sim):
    assert run_simulation(AppConfig()) == sim


def test_cli_simulate(tmp_path, capsys):
    csv_path = tmp_path / "trace.csv"
    assert main(["simulate", "--duration", "20", "--csv", str(csv_path)]) == 0
    assert "calibration_complete" in capsys.readouterr().out
    assert csv_path.read_text().startswith("t,level,score")


def test_cli_bad_config_returns_error(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("nope: 1\n")
    assert main(["-c", str(p), "simulate"]) == 2
