"""Generate the training data (synthetic) and write it to data/*.csv.

timing_data.csv : vehicles in queue, arrival rate -> green seconds needed to clear the queue.
                  Physics: queue q clears at (discharge - arrival) per second, plus start-up loss.
reports.csv     : short text reports labelled emergency (1) or normal (0), with the side mentioned.

The vehicle detector (YOLO) is pretrained on COCO, so it needs no data from here.
"""
import random

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.controllers import MAX_GREEN, MIN_GREEN

DISCHARGE_RATE = 0.5
STARTUP_LOSS_S = 2.0


def make_timing_data(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    vehicles = rng.integers(0, 80, n)
    arrival = rng.uniform(0.02, 0.30, n)
    needed = STARTUP_LOSS_S + vehicles / (DISCHARGE_RATE - arrival) + rng.normal(0, 2, n)
    green = np.clip(needed, MIN_GREEN, MAX_GREEN).round(1)
    return pd.DataFrame({"vehicles": vehicles, "arrival_rate": arrival.round(3), "green_s": green})


SIDE_WORDS = {"N": "north", "E": "east", "S": "south", "W": "west"}
EMERGENCY_VEHICLES = [
    "ambulance", "fire truck", "fire engine", "police car", "police van", "emergency vehicle",
    "fire brigade vehicle", "medical response vehicle", "paramedic car", "rescue van",
]
EMERGENCY_TEMPLATES = [
    "{v} approaching from the {s}",
    "{v} coming from {s} side with siren on",
    "siren heard, {v} on the {s} road",
    "urgent: {v} arriving from the {s}",
    "{v} rushing to the junction from the {s}",
    "clear the {s} road for the {v}",
    "{v} with flashing lights on the {s} approach",
    "emergency! {v} heading to the junction from {s}",
    "please give way to the {v} on the {s} lane",
    "{v} responding, entering from the {s}",
]
NORMAL_VEHICLES = [
    "car", "bus", "school bus", "truck", "bike", "auto rickshaw", "tractor", "delivery van",
    "taxi", "cyclist", "scooter", "garbage truck",
]
NORMAL_TEMPLATES = [
    "heavy traffic on the {s} road",
    "a few {v}s waiting on the {s} side",
    "{v} stopped at the {s} lane",
    "light traffic from {s}",
    "{v} parked near the {s} junction",
    "slow moving {v}s on the {s} road",
    "road is clear on the {s} side",
    "{v} broke down on the {s} approach",
    "queue of {v}s building on the {s}",
    "pedestrians crossing at the {s} arm",
    "traffic moving smoothly from the {s}",
    "{v} waiting for passengers on the {s} road",
    # hard negatives: emergency words, but no emergency
    "police officer directing traffic on the {s} road",
    "fire station is near the {s} road, traffic normal",
    "ambulance station on the {s} side, road clear",
]
PREFIXES = ["", "", "", "report: ", "update - ", "alert: ", "info: "]


def make_reports(n=3000, seed=0):
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        label = i % 2  # balanced classes
        side = rnd.choice(list(SIDE_WORDS))
        if label:
            text = rnd.choice(EMERGENCY_TEMPLATES).format(v=rnd.choice(EMERGENCY_VEHICLES), s=SIDE_WORDS[side])
        else:
            text = rnd.choice(NORMAL_TEMPLATES).format(v=rnd.choice(NORMAL_VEHICLES), s=SIDE_WORDS[side])
        text = rnd.choice(PREFIXES) + text
        if rnd.random() < 0.3:
            text = text.capitalize()
        rows.append((text, label, side))
    return pd.DataFrame(rows, columns=["text", "is_emergency", "side"])


def write_all():
    DATA_DIR.mkdir(exist_ok=True)
    timing = make_timing_data()
    reports = make_reports()
    timing.to_csv(DATA_DIR / "timing_data.csv", index=False)
    reports.to_csv(DATA_DIR / "reports.csv", index=False)
    return timing, reports


if __name__ == "__main__":
    t, r = write_all()
    print(f"timing_data.csv: {len(t)} rows, reports.csv: {len(r)} rows")
