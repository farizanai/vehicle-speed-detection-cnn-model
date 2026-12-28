"""Compares the original and improved methods on the same simulated traffic.

    python -m speedcam.benchmark
"""
import numpy as np

from .geometry import RoadPlane
from .original import measure_lane
from .pipeline import speeds_from_detections
from .simulate import HEIGHT, LANES, simulate

ZONE = (4.0, 12.0)
Y_RANGE = (150, 300)
FPS = 25.0


def lane_pixels(camera):
    """Left and right image edges of each lane at the middle of the zone."""
    return [
        tuple(camera.project([(a, 8, 0.7), (b, 8, 0.7)])[:, 0]) for a, b in LANES
    ]


def match(readings, vehicles):
    """Pair each reading with the vehicle that was in that lane at that time."""
    pairs, used, extra = [], set(), 0
    for lane, start, end, kmh in readings:
        best = None
        for i, v in enumerate(vehicles):
            overlap = min(end, v["last"]) - max(start, v["first"])
            if i not in used and v["lane"] == lane and overlap > 0 and (best is None or overlap > best[0]):
                best = (overlap, i)
        if best:
            used.add(best[1])
            pairs.append((kmh, vehicles[best[1]]["kmh"]))
        else:
            extra += 1
    return np.array(pairs), extra


def original(detections, camera, scales):
    out = []
    for lane, x_range in enumerate(lane_pixels(camera), 1):
        for a, b, kmh in measure_lane(detections, x_range, Y_RANGE, scales[lane - 1], FPS):
            out.append((lane, a, b, kmh))
    return out


def improved(detections, camera):
    marks = [(0, 4), (10.5, 4), (10.5, 16), (0, 16)]
    plane = RoadPlane(camera.project([(x, y, 0) for x, y in marks]), marks)
    readings = speeds_from_detections(detections, plane, LANES, ZONE, FPS)
    return [(r.lane, r.start_frame, r.end_frame, r.kmh) for r in readings if r.kmh]


def calibrate(seeds=range(100, 103)):
    """Give the original method its best scale for each lane, on separate traffic."""
    ratios = [[], [], []]
    for seed in seeds:
        detections, vehicles, camera = simulate(seed)
        for lane in (1, 2, 3):
            found = [r for r in original(detections, camera, (1, 1, 1)) if r[0] == lane]
            pairs, _ = match(found, vehicles)
            ratios[lane - 1] += list(pairs[:, 0] / pairs[:, 1])
    return [float(np.median(r)) for r in ratios]


def summary(pairs):
    error = pairs[:, 0] - pairs[:, 1]
    percent = np.abs(error) / pairs[:, 1] * 100
    return dict(
        mean_percent=percent.mean(),
        median_percent=np.median(percent),
        rmse=np.sqrt((error**2).mean()),
        within_3=(np.abs(error) <= 3).mean() * 100,
    )


def run(seeds=range(8), **settings):
    scales = calibrate()
    results = {"original": [[], 0], "improved": [[], 0]}
    total = 0
    for seed in seeds:
        detections, vehicles, camera = simulate(seed, **settings)
        total += len(vehicles)
        for name, found in (
            ("original", original(detections, camera, scales)),
            ("improved", improved(detections, camera)),
        ):
            pairs, extra = match(found, vehicles)
            results[name][0].append(pairs)
            results[name][1] += extra
    return {k: (np.concatenate(p), e) for k, (p, e) in results.items()}, total


if __name__ == "__main__":
    results, total = run()
    print(f"{total} simulated vehicles\n")
    print(f"{'':10}{'measured':>10}{'mean error':>12}{'median':>9}{'RMSE km/h':>11}{'within 3':>10}{'extra':>7}")
    for name, (pairs, extra) in results.items():
        s = summary(pairs)
        print(
            f"{name:10}{len(pairs):>10}{s['mean_percent']:>11.1f}%{s['median_percent']:>8.1f}%"
            f"{s['rmse']:>11.2f}{s['within_3']:>9.0f}%{extra:>7}"
        )
