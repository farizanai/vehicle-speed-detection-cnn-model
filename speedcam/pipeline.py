"""Detections in, speeds out."""
from .speed import measure
from .tracker import Tracker


def speeds_from_detections(detections, plane, lanes, zone, fps, labels=None, **options):
    tracker = Tracker()
    for frame, boxes in enumerate(detections):
        tracker.update(frame, boxes, labels[frame] if labels else None)
    readings = (measure(t, plane, lanes, zone, fps, **options) for t in tracker.close())
    return sorted((r for r in readings if r), key=lambda r: r.start_frame)
