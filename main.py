"""Compare controllers on the same simulated traffic, then test emergency handling.

Run: python main.py   (run `python train.py` first, or models are trained on the fly)
Writes outputs/results.csv and outputs/comparison.png.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import ml_timing, nlp
from src.config import OUTPUTS_DIR
from src.controllers import EarlyCutoffController, EmergencyController, FixedController, MLController
from src.simulation import run

SCENARIOS = {
    "light (0.05 veh/s per side)": {s: 0.05 for s in "NESW"},
    "uneven (N busy, others light)": {"N": 0.25, "E": 0.05, "S": 0.10, "W": 0.03},
    "heavy (0.14 veh/s per side)": {s: 0.14 for s in "NESW"},
}
# Text reports arriving during the hour: (time in s, message, how long the emergency lasts in s)
REPORTS = [
    (600, "ambulance approaching from the east", 20),
    (1500, "fire truck coming from south side with siren on", 20),
    (2400, "Siren wailing, paramedics heading in from the west", 20),
    (3000, "heavy traffic on the north road", 20),  # not an emergency, must be ignored
]


def print_header(extra=""):
    print(f"  {'controller':<24}{'served':>8}{'waiting':>9}{'avg wait':>10}{'max wait':>10}{'max queue':>11}{extra}")


def print_row(r, extra=""):
    print(
        f"  {r['controller']:<24}{r['served']:>8}{r['still_waiting']:>9}"
        f"{r['avg_wait_s']:>9.1f}s{r['max_wait_s']:>9}s{r['max_queue']:>11}{extra}"
    )


def main():
    timing_model = ml_timing.load_or_train()
    nlp_model = nlp.load_or_train()
    rows = []

    for label, rates in SCENARIOS.items():
        print(f"\n{label}")
        print_header()
        for c in (FixedController(30), EarlyCutoffController(), MLController(timing_model)):
            r = run(c, rates)
            print_row(r)
            rows.append({"scenario": label, **{k: v for k, v in r.items() if k != "log"}})

    # Emergency test: the NLP model turns text reports into (time, side) events.
    emergencies = []
    for t, text, dur in REPORTS:
        is_em, side = nlp.parse_report(nlp_model, text)
        print(f"report @{t}s: {text!r} -> emergency={is_em}, side={side}")
        if is_em and side:
            emergencies.append((t, side, dur))
    print(f"\nemergency test (NLP detected {len(emergencies)} of {len(REPORTS)} reports as emergencies: {emergencies})")
    print_header(f"{'em avg delay':>14}{'em max delay':>14}")
    rates = SCENARIOS["light (0.05 veh/s per side)"]
    for c in (FixedController(30), EarlyCutoffController(), EmergencyController(EarlyCutoffController())):
        r = run(c, rates, emergencies=emergencies)
        print_row(r, f"{r['emergency_avg_delay_s']:>13.1f}s{r['emergency_max_delay_s']:>13}s")
        rows.append({"scenario": "emergency test (light traffic)", **{k: v for k, v in r.items() if k != "log"}})

    df = pd.DataFrame(rows)
    out = OUTPUTS_DIR
    out.mkdir(exist_ok=True)
    df.to_csv(out / "results.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    wait = df[~df["scenario"].str.startswith("emergency")].pivot(index="scenario", columns="controller", values="avg_wait_s")
    wait.plot.bar(ax=axes[0], rot=15)
    axes[0].set_ylabel("average wait (s)")
    axes[0].set_title("Average vehicle wait")
    em = df[df["scenario"].str.startswith("emergency")].set_index("controller")["emergency_avg_delay_s"]
    em.plot.bar(ax=axes[1], rot=15, color="tab:red")
    axes[1].set_ylabel("seconds until emergency side gets green")
    axes[1].set_title("Emergency response delay")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=120)
    print(f"\nSaved {out / 'results.csv'} and {out / 'comparison.png'}")


if __name__ == "__main__":
    main()
