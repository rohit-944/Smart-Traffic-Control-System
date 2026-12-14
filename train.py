"""Generate data, train the timing and NLP models, evaluate them, save to models/ and outputs/metrics.json.

Run: python train.py
"""
import json

import joblib
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from src import ml_timing, nlp
from src.config import MODELS_DIR, OUTPUTS_DIR
from src.data_gen import write_all

# Hand-written sentences with wording that is NOT in the generator templates.
HANDWRITTEN = [
    ("Siren wailing, paramedics heading in from the west", 1, "W"),
    ("Fire engine is two blocks away on the north side, please open the signal", 1, "N"),
    ("police cruiser with lights on approaching east", 1, "E"),
    ("rescue ambulance incoming from south", 1, "S"),
    ("Need green for the ambulance on the east road right now", 1, "E"),
    ("Cars are queuing up on the south road", 0, "S"),
    ("Smooth flow on the west approach", 0, "W"),
    ("a bus broke down near the north lane", 0, "N"),
    ("Two cyclists crossing the east junction", 0, "E"),
    ("trucks are slow today on west road", 0, "W"),
    ("Highway is empty", 0, None),
    ("A fire truck is parked at the station, traffic normal on the north road", 0, "N"),
]


def main():
    OUTPUTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    timing, reports = write_all()
    print(f"Generated data/timing_data.csv ({len(timing)} rows) and data/reports.csv ({len(reports)} rows)")

    # --- timing model ---
    tr, te = train_test_split(timing, test_size=0.2, random_state=0)
    model = ml_timing.train_model(tr)
    pred = model.predict(te[ml_timing.FEATURES].values)
    timing_metrics = {"mae_s": round(mean_absolute_error(te["green_s"], pred), 2), "r2": round(r2_score(te["green_s"], pred), 3)}
    joblib.dump(ml_timing.train_model(timing), ml_timing.MODEL_PATH)  # final model on all data

    # --- NLP model ---
    tr, te = train_test_split(reports, test_size=0.2, random_state=0, stratify=reports["is_emergency"])
    clf = nlp.train_classifier(tr)
    heldout_acc = accuracy_score(te["is_emergency"], clf.predict(te["text"]))
    final = nlp.train_classifier(reports)
    joblib.dump(final, nlp.MODEL_PATH)
    results = [(nlp.parse_report(final, t), lab, side, t) for t, lab, side in HANDWRITTEN]
    hand_acc = sum(int(p[0]) == lab for p, lab, _, _ in results) / len(results)
    side_acc = sum(p[1] == side for p, _, side, _ in results) / len(results)
    nlp_metrics = {
        "heldout_accuracy": round(heldout_acc, 3),
        "handwritten_accuracy": round(hand_acc, 3),
        "handwritten_side_accuracy": round(side_acc, 3),
    }
    for (p, lab, side, text) in results:
        if int(p[0]) != lab or p[1] != side:
            print(f"  miss: {text!r} -> emergency={p[0]}, side={p[1]} (expected {bool(lab)}, {side})")

    metrics = {"timing_model": timing_metrics, "nlp_model": nlp_metrics}
    (OUTPUTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print("Saved models/timing_model.joblib, models/nlp_model.joblib, outputs/metrics.json")


if __name__ == "__main__":
    main()
