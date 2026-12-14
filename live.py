"""Live control: camera -> YOLO vehicle counts -> controller -> signal display.

Examples:
  python live.py --source 0                    # one camera, split into 4 quadrants (N=top-left, E=top-right, S=bottom-right, W=bottom-left)
  python live.py --source traffic.mp4          # same, from a video file
  python live.py --cams 0 1 2 3                # one camera per side, order N E S W

Press q in the window to quit.
"""
import argparse
import time
from pathlib import Path

import cv2

from src import nlp
from src.config import REPORTS_FILE
from src.controllers import EarlyCutoffController, EmergencyController, FixedController, SIDES, YELLOW
from src.detection import count_vehicles

DETECT_EVERY_S = 1.0  # run YOLO at most once per second (it is the slow part)
EMERGENCY_HOLD_S = 20  # how long a reported emergency keeps its green


def set_signal(side, state):
    """Hook for real hardware. Replace the body to drive a relay, Arduino (pyserial), GPIO, etc.
    side: 'N'|'E'|'S'|'W', state: 'green'|'yellow'|'red' (all other sides are red)."""
    print(f"[signal] {side} -> {state}")


def open_sources(args):
    if args.cams:
        if len(args.cams) != 4:
            raise SystemExit("--cams needs exactly 4 sources (N E S W)")
        srcs = [int(c) if c.isdigit() else c for c in args.cams]
        return [cv2.VideoCapture(s) for s in srcs], False
    src = int(args.source) if args.source.isdigit() else args.source
    return [cv2.VideoCapture(src)], True


def read_sides(caps, quadrants):
    """Return dict side -> frame, or None if a source ended."""
    if quadrants:
        ok, frame = caps[0].read()
        if not ok:
            return None
        h, w = frame.shape[:2]
        return {
            "N": frame[: h // 2, : w // 2],
            "E": frame[: h // 2, w // 2:],
            "S": frame[h // 2:, w // 2:],
            "W": frame[h // 2:, : w // 2],
        }
    frames = {}
    for side, cap in zip(SIDES, caps):
        ok, frame = cap.read()
        if not ok:
            return None
        frames[side] = frame
    return frames


def draw(frames, queues, current, state, elapsed, mode):
    tiles = []
    for side in SIDES:
        img = cv2.resize(frames[side], (480, 270))
        if side == current:
            color = (0, 200, 0) if state == "green" else (0, 220, 255)
        else:
            color = (0, 0, 220)
        cv2.rectangle(img, (0, 0), (479, 269), color, 8)
        label = f"{side}: {queues[side]} vehicles  {state.upper() if side == current else 'RED'}"
        cv2.putText(img, label, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        tiles.append(img)
    grid = cv2.vconcat([cv2.hconcat(tiles[:2]), cv2.hconcat(tiles[2:])])
    cv2.putText(grid, f"{mode}  phase time: {elapsed:.0f}s", (15, 535),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="single camera index or video file (split into 4 quadrants)")
    p.add_argument("--cams", nargs="*", help="four sources, one per side in order N E S W")
    p.add_argument("--reports", default=str(REPORTS_FILE), help="text file; each new line is a report (e.g. 'ambulance coming from the north')")
    p.add_argument("--fixed", type=int, default=0, help="use a fixed timer of this many seconds instead of adaptive control")
    args = p.parse_args()

    caps, quadrants = open_sources(args)
    controller = FixedController(args.fixed) if args.fixed else EmergencyController(EarlyCutoffController())
    nlp_model = nlp.load_or_train()
    reports_path, seen_lines, emergency_until = Path(args.reports), 0, 0.0
    if reports_path.exists():  # ignore old lines
        seen_lines = len(reports_path.read_text().splitlines())
    mode = f"fixed {args.fixed}s" if args.fixed else "early-cutoff + emergency"
    next_side = getattr(controller, "next_side", lambda cur, q: SIDES[(SIDES.index(cur) + 1) % 4])

    queues = {s: 0 for s in SIDES}
    last_detect = 0.0
    current, state = SIDES[0], "green"
    phase_start = time.time()
    set_signal(current, state)

    try:
        while True:
            frames = read_sides(caps, quadrants)
            if frames is None:
                print("Video source ended or camera unavailable.")
                break

            now = time.time()
            if now - last_detect >= DETECT_EVERY_S:
                queues = {s: count_vehicles(frames[s]) for s in SIDES}
                last_detect = now

            if hasattr(controller, "trigger"):
                if reports_path.exists():
                    lines = reports_path.read_text().splitlines()
                    for text in lines[seen_lines:]:
                        is_em, side = nlp.parse_report(nlp_model, text)
                        print(f"[report] {text!r} -> emergency={is_em}, side={side}")
                        if is_em and side:
                            controller.trigger(side)
                            emergency_until = now + EMERGENCY_HOLD_S
                    seen_lines = len(lines)
                if controller.emergency and now >= emergency_until:
                    controller.clear()

            elapsed = now - phase_start
            if state == "green":
                if controller.end_green(current, int(elapsed), queues):
                    state, phase_start = "yellow", now
                    set_signal(current, state)
            elif elapsed >= YELLOW:
                set_signal(current, "red")
                current = next_side(current, queues)
                state, phase_start = "green", now
                set_signal(current, state)

            cv2.imshow("Smart traffic signal", draw(frames, queues, current, state, elapsed, mode))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        for c in caps:
            c.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
