"""
Math helper functions for the correlative scan matcher.

Author
------
Nantha Kumar Sunder
"""

import numpy as np


def matrix_to_pose(matrix):
    """
    Convert a 3x3 matrix to a (x, y, theta) pose.

    Parameters
    ----------
    matrix : numpy array
        Matrix with shape (3, 3).

    Returns
    -------
    pose : numpy array
        Pose with shape (3, 1).
    """
    return np.array(
        [matrix[0, 2], matrix[1, 2], wrap_to_pi(np.arctan2(matrix[1, 0], matrix[0, 0]))]
    ).reshape(3, 1)


def move_to_pose(pose, delta_pose):
    """
    Moving a pose by a delta pose.

    Parameters
    ----------
    pose : numpy array
        Current pose with shape (3, 1).
    delta_pose : numpy array
        Delta pose with shape (3, 1).

    Returns
    -------
    new_pose : numpy array
        New pose with shape (3, 1).
    """
    pose_mat = pose_to_matrix(pose)
    delta_pose_mat = pose_to_matrix(delta_pose)
    new_pose_mat = delta_pose_mat @ pose_mat
    return matrix_to_pose(new_pose_mat)


def pol_to_cart(angles, ranges):
    """
    Convert polar coordinates to cartesian coordinates.

    Parameters
    ----------
    angles : numpy array
        The angles of the points in the scan.
    ranges : numpy array
        The ranges of the points in the scan.

    Returns
    -------
    x : numpy array
        The x coordinates of the points in the scan.
    y : numpy array
        The y coordinates of the points in the scan.
    """
    x = ranges * np.cos(angles)
    y = ranges * np.sin(angles)
    return x, y


def pose_to_matrix(pose):
    """
    Convert a (x, y, theta) pose to a 3x3 matrix.

    Parameters
    ----------
    pose : numpy array
        Pose with shape (3, 1).

    Returns
    -------
    matrix : numpy array
        Matrix with shape (3, 3).
    """
    return np.array(
        [
            [np.cos(pose[2, 0]), -np.sin(pose[2, 0]), pose[0, 0]],
            [np.sin(pose[2, 0]), np.cos(pose[2, 0]), pose[1, 0]],
            [0, 0, 1],
        ]
    )


def range_to_cart(ranges):
    """
    Convert range-bearing to Cartesian coordinates and filter outliers.

    Parameters
    ----------
    ranges : numpy array
        The ranges of the points in the scan.

    Returns
    -------
    scan : numpy array
        The scan in Cartesian coordinates.
    """
    max_range = 20
    is_bad = np.logical_or.reduce((ranges < 0.1, ranges > max_range))

    angles = np.radians(np.linspace(-90, 90, len(ranges)))

    angles = angles[~is_bad]
    ranges = ranges[~is_bad]

    xs, ys = pol_to_cart(angles, ranges)
    scan = np.vstack((xs, ys))

    return scan


def theta_to_rot(theta):
    """
    Convert an angle to a rotation matrix.

    Parameters
    ----------
    theta : float
        Angle in radians

    Returns
    -------
    R : numpy array
        Rotation matrix.
    """
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def wrap_to_pi(angle):
    """
    Wrap an angle to [-pi, pi].

    Parameters
    ----------
    angle : float
        The angle to wrap.

    Returns
    -------
    wrapped_angle : float
        The wrapped angle.
    """
    return ((angle + np.pi) % (2 * np.pi)) - np.pi
