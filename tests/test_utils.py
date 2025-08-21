"""
Test cases for the utility functions.

Author
------
Nantha Kumar Sunder
"""

import numpy as np
from correlative_scan_matcher.utils import theta_to_rot, transform_scan


class TestUtils:
    """Test cases for utility functions."""

    def test_theta_to_rot_zero_angle(self):
        """Test rotation matrix for zero angle."""
        theta = 0.0
        R = theta_to_rot(theta)
        expected = np.array([[1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_array_almost_equal(R, expected)

    def test_theta_to_rot_pi_over_2(self):
        """Test rotation matrix for 90 degrees."""
        theta = np.pi / 2
        R = theta_to_rot(theta)
        expected = np.array([[0.0, -1.0], [1.0, 0.0]])
        np.testing.assert_array_almost_equal(R, expected)

    def test_theta_to_rot_pi(self):
        """Test rotation matrix for 180 degrees."""
        theta = np.pi
        R = theta_to_rot(theta)
        expected = np.array([[-1.0, 0.0], [0.0, -1.0]])
        np.testing.assert_array_almost_equal(R, expected)

    def test_theta_to_rot_negative_angle(self):
        """Test rotation matrix for negative angle."""
        theta = -np.pi / 4
        R = theta_to_rot(theta)
        expected = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        np.testing.assert_array_almost_equal(R, expected)

    def test_transform_scan_translation_only(self):
        """Test scan transformation with translation only."""
        scan = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        pose = np.array([[2.0], [3.0], [0.0]])  # x=2, y=3, theta=0
        transformed = transform_scan(scan, pose)
        expected = scan + np.array([[2.0], [3.0]])
        np.testing.assert_array_almost_equal(transformed, expected)

    def test_transform_scan_rotation_only(self):
        """Test scan transformation with rotation only."""
        scan = np.array([[1.0, 0.0], [0.0, 1.0]])
        pose = np.array([[0.0], [0.0], [np.pi / 2]])  # x=0, y=0, theta=90°
        transformed = transform_scan(scan, pose)
        expected = np.array([[0.0, -1.0], [1.0, 0.0]])
        np.testing.assert_array_almost_equal(transformed, expected)

    def test_transform_scan_combined(self):
        """Test scan transformation with both translation and rotation."""
        scan = np.array([[1.0], [0.0]])
        pose = np.array([[2.0], [3.0], [np.pi / 2]])  # x=2, y=3, theta=90°
        transformed = transform_scan(scan, pose)
        expected = np.array([[2.0], [4.0]])  # R*[1,0] + [2,3] = [2,4]
        np.testing.assert_array_almost_equal(transformed, expected)
