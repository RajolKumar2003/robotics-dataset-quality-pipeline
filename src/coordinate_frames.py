import numpy as np

def transform_points_2d(points_xy, rotation_rad, translation_xy):
    """Transform Nx2 points using a 2D rigid transform."""
    points = np.asarray(points_xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_xy must have shape (N, 2)")
    c, s = np.cos(rotation_rad), np.sin(rotation_rad)
    rotation = np.array([[c,-s],[s,c]])
    translation = np.asarray(translation_xy, dtype=float).reshape(1,2)
    return points @ rotation.T + translation
