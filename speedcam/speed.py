"""Turns a track into a speed, or explains why it can't."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Reading:
    track_id: int
    label: str
    lane: int
    start_frame: int
    end_frame: int
    kmh: float | None
    note: str = "ok"


def robust_slope(t, y):
    """Median slope over all pairs of points, so a few bad boxes don't matter."""
    i, j = np.triu_indices(len(t), 1)
    return float(np.median((y[j] - y[i]) / (t[j] - t[i])))


def measure(track, plane, lanes, zone, fps, min_points=6, min_distance=3.0, max_error=0.6):
    """Speed of one track while it is inside the measuring zone.

    lanes: (left, right) edges of each lane in meters.
    zone:  (near, far) distance along the road in meters.
    """
    boxes = np.asarray(track.boxes)
    # The bottom edge of the box is where the vehicle meets the road.
    ground = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    road = plane.to_road(ground)
    frames = np.asarray(track.frames, float)
    inside = (road[:, 1] >= zone[0]) & (road[:, 1] <= zone[1])
    if not inside.any():
        return None
    road, frames = road[inside], frames[inside]

    across = float(np.median(road[:, 0]))
    lane = next((n for n, (a, b) in enumerate(lanes, 1) if a <= across < b), 0)
    base = (track.id, track.label, lane, int(frames[0]), int(frames[-1]))
    if len(frames) < min_points:
        return Reading(*base, None, "too few detections")
    if np.ptp(road[:, 1]) < min_distance:
        return Reading(*base, None, "seen for too short a distance")
    seconds = frames / fps
    slope = robust_slope(seconds, road[:, 1])
    offset = np.median(road[:, 1] - slope * seconds)
    error = float(np.median(np.abs(road[:, 1] - slope * seconds - offset)))
    if error > max_error:
        return Reading(*base, None, "speed not steady")
    if lane == 0:
        return Reading(*base, None, "outside the lanes")
    return Reading(*base, abs(slope) * 3.6)
