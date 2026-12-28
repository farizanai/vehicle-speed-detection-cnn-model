"""A simulated road with known speeds, for testing without video."""
import numpy as np

LANES = [(0.0, 3.5), (3.5, 7.0), (7.0, 10.5)]
WIDTH, HEIGHT = 1080, 606


class Camera:
    """Pinhole camera on a pole, looking down along the road."""

    def __init__(self, height=7.0, tilt=40.0, focal=640.0, x=5.25):
        self.height, self.focal, self.x = height, focal, x
        self.sin, self.cos = np.sin(np.radians(tilt)), np.cos(np.radians(tilt))

    def project(self, points):
        p = np.atleast_2d(np.asarray(points, float))
        x, along, up = p[:, 0] - self.x, p[:, 1], p[:, 2] - self.height
        depth = along * self.cos - up * self.sin
        down = -along * self.sin - up * self.cos
        return np.c_[WIDTH / 2 + self.focal * x / depth, HEIGHT / 2 + self.focal * down / depth]

    def box(self, x, along, size):
        w, length, h = size
        corners = [(x + a * w / 2, along + b, c) for a in (-1, 1) for b in (0, length) for c in (0, h)]
        q = self.project(corners)
        return np.r_[q.min(0), q.max(0)]


def simulate(seed=0, seconds=240, fps=25.0, noise=4.0, miss=0.08, lost=0.04, gap=2.6):
    """Returns detections per frame and the true speed of each vehicle.

    noise: detector error for each box edge, in pixels.
    miss:  chance that a vehicle isn't detected in a frame.
    lost:  chance that a vehicle disappears for good partway through. In the
           2021 results, this happened to about 4 of 101 cars.
    """
    rng = np.random.default_rng(seed)
    camera, frames = Camera(), int(seconds * fps)
    detections = [[] for _ in range(frames)]
    vehicles = []
    for lane, (left, right) in enumerate(LANES, 1):
        t, flow = rng.uniform(0, 3), rng.uniform(25, 60)
        while t < seconds - 8:
            if rng.random() < 0.15:
                flow = rng.uniform(18, 60)
            kmh = float(np.clip(rng.normal(flow, 3), 15, 65))
            size = (rng.uniform(1.65, 1.85), rng.uniform(3.6, 4.7), rng.uniform(1.4, 1.65))
            x = (left + right) / 2 + rng.normal(0, 0.2)
            vehicles.append(dict(lane=lane, kmh=kmh, start=t, x=x, size=size))
            t += gap + 22 / (kmh / 3.6) * rng.uniform(0.4, 1.0) + rng.exponential(1.5)
    for v in vehicles:
        ends = rng.uniform(6, 10) if rng.random() < lost else np.inf
        for frame in range(int(v["start"] * fps), frames):
            along = 1.0 + (frame / fps - v["start"]) * v["kmh"] / 3.6
            if along > 24:
                break
            box = camera.box(v["x"], along, v["size"])
            if box[1] < 0 or box[3] > HEIGHT:
                continue
            v.setdefault("first", frame)
            v["last"] = frame
            if rng.random() > miss and along < ends:
                detections[frame].append(box + rng.normal(0, noise, 4))
    return detections, [v for v in vehicles if "first" in v], camera
