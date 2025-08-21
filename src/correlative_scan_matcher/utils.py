"""
Utilities for the correlative scan matcher.

Author
------
Nantha Kumar Sunder
"""

import numpy as np


def theta_to_rot(theta):
    """
    Convert angle in radians to rotation matrix.

    Parameters
    ----------
    theta : float
        Angle in radians.

    Returns
    -------
    R : numpy array
        Rotation matrix with shape (2, 2)
    """
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def transform_scan(scan, pose):
    """
    Transform scan 2xN by pose 3x1 (x, y, theta).

    Parameters
    ----------
    scan : numpy array
        Scan points with shape (2, N)
    pose : numpy array
        Pose with shape (3, 1)

    Returns
    -------
    transformed_scan : numpy array
        Transformed scan points with shape (2, N)
    """
    # Extract rotation matrix and translation vector
    R = theta_to_rot(pose[2][0])
    t = pose[0:2].reshape(2, 1)
    # Perform the transformation and return the result
    return R @ scan + t
