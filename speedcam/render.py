"""Draws the simulated road as a video, to try the full program without footage.

    python -m speedcam.render demo.mp4
"""
import sys

import cv2
import numpy as np

from .simulate import HEIGHT, LANES, WIDTH, simulate

COLORS = [(214, 214, 208), (70, 62, 58), (58, 64, 168), (150, 104, 52), (176, 150, 60)]


def road(camera):
    rng = np.random.default_rng(1)
    image = np.full((HEIGHT, WIDTH, 3), (92, 98, 98), np.uint8)
    for edge in (0, 3.5, 7, 10.5):
        q = camera.project([(edge - 0.07, 2.4, 0), (edge + 0.07, 2.4, 0), (edge + 0.07, 40, 0), (edge - 0.07, 40, 0)])
        cv2.fillPoly(image, [q.astype(np.int32)], (222, 226, 226), cv2.LINE_AA)
    return np.clip(image + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)


def draw_car(image, camera, x, along, size, color):
    w, length, h = size

    def face(points, shade):
        q = camera.project(points).astype(np.int32)
        cv2.fillPoly(image, [q], tuple(int(c * shade) for c in color), cv2.LINE_AA)

    a, b = x - w / 2, x + w / 2
    for side in (a, b):
        face([(side, along, 0.1), (side, along + length, 0.1), (side, along + length, h * 0.6), (side, along, h * 0.6)], 0.6)
    face([(a, along, 0.1), (b, along, 0.1), (b, along, h * 0.6), (a, along, h * 0.6)], 0.8)
    face([(a, along, h * 0.6), (b, along, h * 0.6), (b, along + length, h * 0.6), (a, along + length, h * 0.6)], 1.0)
    c, d = x - w * 0.4, x + w * 0.4
    face([(a, along + length * 0.15, h * 0.6), (b, along + length * 0.15, h * 0.6), (d, along + length * 0.3, h), (c, along + length * 0.3, h)], 0.35)
    face([(c, along + length * 0.3, h), (d, along + length * 0.3, h), (d, along + length * 0.7, h), (c, along + length * 0.7, h)], 0.95)


def render(path, seconds=40, seed=3, fps=25.0):
    _, vehicles, camera = simulate(seed, seconds, fps)
    background, rng = road(camera), np.random.default_rng(2)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    for frame in range(int(seconds * fps)):
        image, now = background.copy(), []
        for i, v in enumerate(vehicles):
            along = 1.0 + (frame / fps - v["start"]) * v["kmh"] / 3.6
            if frame / fps >= v["start"] and along < 30:
                now.append((along, i, v))
        for along, i, v in sorted(now, key=lambda n: -n[0]):
            draw_car(image, camera, v["x"], along, v["size"], COLORS[i % len(COLORS)])
        writer.write(cv2.add(image, rng.integers(0, 5, image.shape, dtype=np.uint8)))
    writer.release()
    return vehicles


if __name__ == "__main__":
    render(sys.argv[1] if len(sys.argv) > 1 else "demo.mp4")
