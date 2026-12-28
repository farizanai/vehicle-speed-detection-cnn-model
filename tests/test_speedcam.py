import json
from pathlib import Path

import numpy as np
import pytest

from speedcam.benchmark import FPS, ZONE, run, summary
from speedcam.detector import MotionDetector
from speedcam.geometry import RoadPlane
from speedcam.recheck_2021 import errors, load
from speedcam.render import render
from speedcam.run import process
from speedcam.simulate import LANES, Camera
from speedcam.speed import measure, robust_slope
from speedcam.tracker import Track, Tracker

ROOT = Path(__file__).parent.parent
MARKS = [(0, 4), (10.5, 4), (10.5, 16), (0, 16)]


def plane():
    return RoadPlane(Camera().project([(x, y, 0) for x, y in MARKS]), MARKS)


def test_road_plane_recovers_positions():
    points = [(2.0, 6.0), (8.0, 11.0)]
    seen = Camera().project([(x, y, 0) for x, y in points])
    assert np.allclose(plane().to_road(seen), points, atol=1e-6)


def test_road_plane_rejects_bad_points():
    with pytest.raises(ValueError):
        RoadPlane([(0, 0), (1, 1), (2, 2), (3, 3)], [(0, 0), (1, 1), (2, 2), (3, 3)])


def test_robust_slope_ignores_an_outlier():
    t = np.arange(10.0)
    y = 3 * t
    y[4] += 50
    assert robust_slope(t, y) == pytest.approx(3)


def test_tracker_keeps_two_cars_apart_after_one_is_lost():
    tracker = Tracker()
    for f in range(8):
        tracker.update(f, [(100, 400 - 20 * f, 200, 500 - 20 * f)])
    for f in range(20, 28):
        tracker.update(f, [(100, 400 - 20 * (f - 20), 200, 500 - 20 * (f - 20))])
    assert len(tracker.close()) == 2


def car_track(kmh, frames):
    camera = Camera()
    boxes = [camera.box(1.7, 4.0 + f / FPS * kmh / 3.6, (1.75, 4.2, 1.5)) for f in frames]
    return Track(1, "car", list(frames), boxes)


def test_measure_known_speed():
    reading = measure(car_track(50, range(12)), plane(), LANES, ZONE, FPS)
    assert reading.lane == 1
    assert reading.kmh == pytest.approx(50, abs=0.1)


def test_measure_refuses_short_tracks():
    reading = measure(car_track(50, range(3)), plane(), LANES, ZONE, FPS)
    assert reading.kmh is None and reading.note == "too few detections"


def test_recorded_data_matches_the_report():
    lane, _, measured, reference = load()
    for number, percent in ((1, 11.711), (2, 9.466), (3, 12.298)):
        assert errors(measured[lane == number], reference[lane == number])["percent"] == pytest.approx(percent, abs=0.005)


def test_improved_method_beats_the_original():
    results, _ = run(range(2))
    old, new = summary(results["original"][0]), summary(results["improved"][0])
    assert new["mean_percent"] < old["mean_percent"] / 2


def test_full_program_on_a_rendered_video(tmp_path):
    vehicles = render(tmp_path / "demo.mp4", seconds=20)
    readings, _, fps = process(tmp_path / "demo.mp4", ROOT / "data/example_camera.json", MotionDetector())
    assert fps == pytest.approx(25)
    checked = 0
    for r in readings:
        if r.kmh is None:
            continue
        near = [v for v in vehicles if v["lane"] == r.lane and v["first"] - 5 <= r.start_frame <= v["last"]]
        assert min(abs(v["kmh"] - r.kmh) / v["kmh"] for v in near) < 0.06
        checked += 1
    assert checked == 5  # the clip has seven cars, two during the warm-up
