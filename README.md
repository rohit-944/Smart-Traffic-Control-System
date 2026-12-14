# Smart-Traffic-Controll-System

An adaptive traffic signal for a four-way intersection (North, East, South, West). It counts vehicles on each side with **YOLOv8**, sets green times from the queue lengths, and gives priority to emergency vehicles reported in text messages using **NLP**. A second-by-second simulation compares it with a normal fixed-timer signal.

![Controller comparison](outputs/comparison.png)

## Features

| Part | Technique | File |
|---|---|---|
| Vehicle counting from camera | YOLOv8 (pretrained on COCO) + OpenCV | `src/detection.py`, `live.py` |
| Green-time prediction | Random forest regressor | `src/ml_timing.py` |
| Emergency report detection | TF-IDF + logistic regression | `src/nlp.py` |
| Signal logic | Fixed timer, early cut-off, ML timing, emergency preemption | `src/controllers.py` |
| Evaluation | 1-second discrete-time simulation | `src/simulation.py` |

### Signal controllers

- **Fixed**: every side gets 30 s of green, whatever the traffic.
- **Early cut-off**: green ends once the side's queue is empty (after a 5 s minimum) or at 60 s. Sides with no waiting vehicles are skipped.
- **ML timing**: early cut-off plus a green-time target predicted by the random forest from the queue length.
- **Emergency**: wraps any controller. When an emergency is reported on a side, that side gets green as soon as the current side has had its 5 s minimum and the 3 s yellow.

## Project structure

```
Smart-Traffic-Controll-System/
├── data/
│   ├── timing_data.csv     # 20,000 rows: vehicles, arrival rate -> green seconds needed
│   ├── reports.csv         # 3,000 labelled text reports (emergency / normal + side)
│   └── reports.txt         # live mode reads new emergency reports from here
├── models/                 # trained models (created by train.py, not in git)
├── outputs/
│   ├── comparison.png      # chart of the simulation results
│   ├── metrics.json        # model scores
│   └── results.csv         # simulation results for every controller and scenario
├── src/
│   ├── config.py           # project paths
│   ├── controllers.py      # signal controllers
│   ├── data_gen.py         # synthetic data generator
│   ├── detection.py        # YOLOv8 vehicle counting
│   ├── ml_timing.py        # green-time model
│   ├── nlp.py              # emergency report classifier
│   └── simulation.py       # intersection simulation
├── tests/
│   └── test_core.py        # pytest tests
├── train.py                # generate data and train both models
├── main.py                 # run the simulation and compare controllers
├── live.py                 # real-time control from a camera or video
├── requirements.txt
└── README.md
```

## Setup

Requires **Python 3.10 or newer**.

```powershell
git clone https://github.com/rohit-944/Smart-Traffic-Controll-System.git
cd Smart-Traffic-Controll-System
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run all commands from the project folder.

**1. Train the models**

```powershell
python train.py
```

Generates `data/*.csv`, trains both models into `models/`, and writes the scores to `outputs/metrics.json`.

**2. Compare the controllers in simulation**

```powershell
python main.py
```

Simulates one hour of traffic for each scenario and writes `outputs/results.csv` and `outputs/comparison.png`. If the models are missing, they are trained automatically.

**3. Live control from a camera or video**

```powershell
python live.py --source 0               # one webcam, split into 4 quadrants
python live.py --source traffic.mp4     # a video file, split into 4 quadrants
python live.py --cams 0 1 2 3           # one camera per side, in order N E S W
python live.py --source 0 --fixed 30    # fixed 30 s timer instead of adaptive control
```

With one source, the frame is split into quadrants: N = top-left, E = top-right, S = bottom-right, W = bottom-left. Press `q` in the window to quit. The YOLO weights (`yolov8n.pt`) download automatically on first use.

To send an emergency in live mode, add a line to `data/reports.txt`, for example:

```
ambulance approaching from the north
```

The NLP model classifies it. If it is an emergency with a known side, that side gets green and keeps it for 20 s.

**4. Run the tests**

```powershell
python -m pytest tests
```

## Results

From `outputs/results.csv`, one hour of simulated traffic:

| Scenario | Fixed 30 s | Early cut-off | ML timing |
|---|---|---|---|
| Light (0.05 veh/s per side) | 45.5 s | **11.7 s** | 11.8 s |
| Uneven (North busy) | 410.6 s | **42.2 s** | 55.8 s |
| Heavy (0.14 veh/s per side) | 371.5 s | **285.6 s** | 297.4 s |

*Average vehicle wait. Lower is better.*

Emergency test (light traffic, 3 emergency reports): the emergency side waited **2.3 s** on average for green with emergency priority, against 20.7 s with early cut-off alone and 61.0 s with the fixed timer. A fourth report, "heavy traffic on the north road", was correctly ignored as not an emergency.

Model scores (`outputs/metrics.json`):

| Model | Metric | Score |
|---|---|---|
| Green-time random forest | Mean absolute error | 0.39 s |
| Green-time random forest | R² | 0.996 |
| Emergency classifier | Held-out accuracy | 100% |
| Emergency classifier | Accuracy on 12 hand-written reports | 100% |

## Training data

Both datasets are synthetic and generated by `src/data_gen.py`:

- `data/timing_data.csv`: green time needed = 2 s start-up + queue / (0.5 − arrival rate), plus noise, clipped to 5–60 s.
- `data/reports.csv`: emergency and normal messages built from templates, including hard negatives such as "police officer directing traffic".

YOLOv8 uses pretrained COCO weights and counts cars, motorcycles, buses and trucks, so it needs no training data here.

## Connecting real signals

`set_signal(side, state)` in `live.py` only prints the signal change. Replace its body with your relay, Arduino (pyserial) or GPIO code.

## Limitations

- Both models are trained on synthetic data, so their scores show how well they learned the generator, not real traffic. Replace the CSVs with real data (same columns) and rerun `train.py`.
- In live mode the queue is the number of vehicles visible in each camera view, not a measured queue length.
- The simulation does not model turning movements, pedestrians or multiple lanes.
- The ML timing controller does not beat plain early cut-off in these scenarios.
