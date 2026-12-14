"""Basic tests. Run from the project root: python -m pytest tests"""
from src.controllers import EarlyCutoffController, EmergencyController, FixedController, MIN_GREEN
from src.data_gen import make_reports, make_timing_data
from src.simulation import run

RATES = {s: 0.05 for s in "NESW"}


def test_simulation_is_deterministic():
    a, b = run(FixedController(30), RATES, duration=600), run(FixedController(30), RATES, duration=600)
    assert a["served"] == b["served"] and a["avg_wait_s"] == b["avg_wait_s"]


def test_early_cutoff_beats_fixed_on_light_traffic():
    fixed = run(FixedController(30), RATES)
    early = run(EarlyCutoffController(), RATES)
    assert early["avg_wait_s"] < fixed["avg_wait_s"]


def test_emergency_gets_green_fast():
    r = run(EmergencyController(EarlyCutoffController()), RATES, emergencies=[(600, "E", 20)])
    assert r["emergency_max_delay_s"] <= MIN_GREEN + 1


def test_generated_data_shapes_and_bounds():
    t = make_timing_data(500)
    assert len(t) == 500 and t["green_s"].between(5, 60).all()
    r = make_reports(100)
    assert set(r["is_emergency"]) == {0, 1} and r["side"].isin(list("NESW")).all()
