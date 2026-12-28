"""Rechecks the speeds recorded in the 2021 project report.

    python -m speedcam.recheck_2021
"""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent.parent / "data" / "measurements_2021.csv"
MAX_FRAMES = 60  # over 2.4 seconds in the zone means the track is broken


def load():
    with open(DATA, newline="") as f:
        rows = list(csv.DictReader(f))
    column = lambda name: np.array([float(r[name]) for r in rows])
    return (
        column("lane").astype(int),
        column("end_frame") - column("start_frame"),
        column("measured_kmh"),
        column("reference_kmh"),
    )


def errors(measured, reference):
    e = measured - reference
    return dict(
        cars=len(e),
        percent=float((np.abs(e) / reference).mean() * 100),
        rmse=float(np.sqrt((e**2).mean())),
        within_3=float((np.abs(e) <= 3).mean() * 100),
    )


def recalibrate(lane, measured, reference):
    """Rescale each lane, always leaving out the car being corrected."""
    out = measured.copy()
    for i in range(len(measured)):
        others = lane == lane[i]
        others[i] = False
        out[i] = measured[i] * np.median(reference[others] / measured[others])
    return out


def main():
    lane, frames, measured, reference = load()
    good = frames <= MAX_FRAMES
    steps = [
        ("As recorded", measured, np.ones(len(good), bool)),
        ("Broken tracks removed", measured, good),
    ]
    fixed = measured.copy()
    fixed[good] = recalibrate(lane[good], measured[good], reference[good])
    steps.append(("Lanes also recalibrated", fixed, good))
    print(f"{'':26}{'cars':>5}{'mean error':>12}{'RMSE km/h':>11}{'within 3 km/h':>15}")
    for name, values, keep in steps:
        for label, pick in [(name, keep)] + [(f"  lane {n}", keep & (lane == n)) for n in (1, 2, 3)]:
            s = errors(values[pick], reference[pick])
            print(f"{label:26}{s['cars']:>5}{s['percent']:>11.1f}%{s['rmse']:>11.2f}{s['within_3']:>14.0f}%")
    fast = good & (reference > 45)
    print(f"\nTypical frames in the zone above 45 km/h: {np.median(frames[fast]):.0f}")
    print(f"One frame of timing error then changes the speed by {100 / np.median(frames[fast]):.0f}%")


if __name__ == "__main__":
    main()
