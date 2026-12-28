"""The 2021 MATLAB method, rewritten in Python for a fair comparison."""
import numpy as np


def measure_lane(detections, x_range, y_range, pixels_per_kmh, fps):
    """detections: one list of (left, top, right, bottom) boxes per frame.

    Uses the straight-line distance between the first and last box centers,
    then divides by one fixed scale for the whole lane.
    """
    low, high = y_range
    points, readings = [], []
    for frame, boxes in enumerate(detections):
        for left, top, right, bottom in boxes:
            x, y = (left + right) / 2, (top + bottom) / 2
            if not x_range[0] < x < x_range[1]:
                continue
            if low < y < high:
                points.append((x, y, frame))
            elif y <= low:
                if len(points) > 1 and points[-1][2] > points[0][2]:
                    (x0, y0, f0), (x1, y1, f1) = points[0], points[-1]
                    pixels = np.hypot(x1 - x0, y1 - y0)
                    readings.append((f0, f1, pixels / pixels_per_kmh / ((f1 - f0) / fps)))
                points = []
    return readings
