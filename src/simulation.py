"""Discrete-time (1 second) simulation of a four-way intersection."""

import random

from src.controllers import SIDES, YELLOW, default_next_side

DISCHARGE_RATE = 0.5  # vehicles per second that cross on green


def run(controller, arrival_rates, duration=3600, seed=1, emergencies=()):
    """Run one simulation and return metrics.

    arrival_rates: dict side -> vehicles per second (Poisson-like arrivals).
    emergencies: list of (time_s, side, duration_s). Controllers with trigger()/clear() react;
    for all controllers we record how long the emergency side waited for green.
    """
    rng = random.Random(seed)
    queues = {s: 0 for s in SIDES}
    arrivals = {s: [] for s in SIDES}  # arrival time of each queued vehicle
    waits = []
    max_queue = 0
    log = []  # (t, side, state) transitions
    events = sorted(emergencies)
    pending, em_delays, clears = {}, [], []

    next_side = getattr(controller, "next_side", default_next_side)
    current = SIDES[0]
    state, elapsed, credit = "green", 0, 0.0
    log.append((0, current, "green"))

    for t in range(duration):
        for ev_t, ev_side, ev_dur in [e for e in events if e[0] == t]:
            pending.setdefault(ev_side, t)
            clears.append((t + ev_dur, ev_side))
            if hasattr(controller, "trigger"):
                controller.trigger(ev_side)
        for _, c_side in [c for c in clears if c[0] == t]:
            if hasattr(controller, "clear"):
                controller.clear(c_side)
        # arrivals (at most one vehicle per side per second)
        for s in SIDES:
            if rng.random() < arrival_rates[s]:
                queues[s] += 1
                arrivals[s].append(t)

        if state == "green":
            credit += DISCHARGE_RATE
            while credit >= 1 and queues[current] > 0:
                credit -= 1
                queues[current] -= 1
                waits.append(t - arrivals[current].pop(0))
            credit = min(credit, 1.0)
            elapsed += 1
            if controller.end_green(current, elapsed, queues):
                state, elapsed = "yellow", 0
                log.append((t, current, "yellow"))
        else:  # yellow: no vehicles cross, then next side turns green
            elapsed += 1
            if elapsed >= YELLOW:
                current = next_side(current, queues)
                state, elapsed, credit = "green", 0, 0.0
                log.append((t, current, "green"))

        if state == "green" and current in pending:
            em_delays.append(t - pending.pop(current))
        max_queue = max(max_queue, max(queues.values()))

    still_waiting = sum(queues.values())
    return {
        "controller": controller.name,
        "served": len(waits),
        "still_waiting": still_waiting,
        "avg_wait_s": sum(waits) / len(waits) if waits else 0.0,
        "max_wait_s": max(waits) if waits else 0,
        "max_queue": max_queue,
        "emergency_avg_delay_s": sum(em_delays) / len(em_delays) if em_delays else 0.0,
        "emergency_max_delay_s": max(em_delays) if em_delays else 0,
        "log": log,
    }
