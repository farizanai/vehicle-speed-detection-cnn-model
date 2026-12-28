"""Follows several vehicles at once by matching boxes between frames."""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Track:
    id: int
    label: str = "vehicle"
    frames: list = field(default_factory=list)
    boxes: list = field(default_factory=list)

    def predict(self, frame):
        """Expected box in a frame, assuming steady movement."""
        box = self.boxes[-1]
        if len(self.boxes) < 2:
            return box
        back = min(3, len(self.boxes) - 1)
        step = (box - self.boxes[-1 - back]) / (self.frames[-1] - self.frames[-1 - back])
        return box + step * (frame - self.frames[-1])


def _cost(predicted, box):
    """Center distance as a share of vehicle size. Lower is a better match."""
    center = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    size = max(np.hypot(predicted[2] - predicted[0], predicted[3] - predicted[1]), 1.0)
    return np.linalg.norm(center(predicted) - center(box)) / size


class Tracker:
    """max_gap: how many missed frames a track survives."""

    def __init__(self, max_gap=5, max_cost=0.45):
        self.max_gap, self.max_cost = max_gap, max_cost
        self.active, self.finished, self._next = [], [], 1

    def update(self, frame, boxes, labels=None):
        """boxes: (left, top, right, bottom) for each detection."""
        boxes = [np.asarray(b, float) for b in boxes]
        labels = labels or ["vehicle"] * len(boxes)
        still = []
        for track in self.active:
            late = frame - track.frames[-1] > self.max_gap
            (self.finished if late else still).append(track)
        self.active = still

        used = set()
        if self.active and boxes:
            cost = np.array([[_cost(t.predict(frame), b) for b in boxes] for t in self.active])
            for i, j in zip(*linear_sum_assignment(np.minimum(cost, 10.0))):
                if cost[i, j] <= self.max_cost:
                    self.active[i].frames.append(frame)
                    self.active[i].boxes.append(boxes[j])
                    used.add(j)
        for j, box in enumerate(boxes):
            if j not in used:
                self.active.append(Track(self._next, labels[j], [frame], [box]))
                self._next += 1
        return self.active

    def close(self):
        self.finished += self.active
        self.active = []
        return self.finished
