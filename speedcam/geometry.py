"""Converts image pixels into positions on the road, in meters."""
import numpy as np


class RoadPlane:
    """Maps image points to the road using four or more known points.

    image_points: pixel positions, such as the corners of a lane marking.
    road_points:  the same points in meters, as (across, along).
    """

    def __init__(self, image_points, road_points):
        image = np.asarray(image_points, float)
        road = np.asarray(road_points, float)
        if len(image) < 4 or len(image) != len(road):
            raise ValueError("Give at least four matching image and road points.")
        rows = []
        for (x, y), (u, v) in zip(image, road):
            rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
            rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
        _, singular, vt = np.linalg.svd(np.asarray(rows))
        if singular[7] < 1e-9 * singular[0]:
            raise ValueError("The points must not lie on one line.")
        self.matrix = vt[-1].reshape(3, 3)

    def to_road(self, points):
        points = np.atleast_2d(np.asarray(points, float))
        mapped = np.c_[points, np.ones(len(points))] @ self.matrix.T
        return mapped[:, :2] / mapped[:, 2:]
