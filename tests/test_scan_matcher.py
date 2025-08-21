"""
Test cases for the scan matcher.

Author
------
Nantha Kumar Sunder
"""

import pytest
import numpy as np
from correlative_scan_matcher.scan_matcher import ScanMatcher


class TestScanMatcher:
    """Test cases for ScanMatcher class."""

    @pytest.fixture
    def scan_matcher(self):
        """Create a ScanMatcher instance for testing."""
        return ScanMatcher(resolution_low=0.5, resolution_high=0.1)

    @pytest.fixture
    def sample_map_data(self):
        """Create sample map point cloud data."""
        # Create a simple L-shaped map
        x_coords = np.concatenate(
            [
                np.linspace(0, 5, 20),  # horizontal line
                np.full(20, 5),  # vertical line
            ]
        )
        y_coords = np.concatenate(
            [
                np.full(20, 0),  # horizontal line
                np.linspace(0, 5, 20),  # vertical line
            ]
        )
        return np.vstack([x_coords, y_coords])

    @pytest.fixture
    def sample_scan_data(self):
        """Create sample scan data."""
        # Create a simple scan pattern
        angles = np.linspace(0, 2 * np.pi, 36)
        ranges = np.ones_like(angles) * 2.0
        x = ranges * np.cos(angles)
        y = ranges * np.sin(angles)
        return np.vstack([x, y])

    @pytest.fixture
    def sample_pose(self):
        """Create sample pose."""
        return np.array([[2.0], [2.0], [0.0]])  # x=2, y=2, theta=0

    @pytest.fixture
    def sample_search_window(self):
        """Create sample search window."""
        return np.array([[1.0], [1.0], [0.5]])  # ±1m in x,y, ±0.5rad in theta

    def test_init(self, scan_matcher):
        """Test ScanMatcher initialization."""
        assert scan_matcher.resolution_low == 0.5
        assert scan_matcher.resolution_high == 0.1

    def test_match_invalid_map_shape(
        self, scan_matcher, sample_scan_data, sample_pose, sample_search_window
    ):
        """Test match method with invalid map point cloud shape."""
        invalid_map = np.random.rand(3, 10)  # 3D instead of 2D
        with pytest.raises(
            ValueError, match="Invalid map point cloud. Expected 2D points"
        ):
            scan_matcher.match(
                invalid_map, sample_scan_data, sample_pose, sample_search_window
            )

    def test_match_invalid_scan_shape(
        self, scan_matcher, sample_map_data, sample_pose, sample_search_window
    ):
        """Test match method with invalid scan shape."""
        invalid_scan = np.random.rand(3, 10)  # 3D instead of 2D
        with pytest.raises(ValueError, match="Invalid scan data. Expected 2D points"):
            scan_matcher.match(
                sample_map_data, invalid_scan, sample_pose, sample_search_window
            )

    def test_match_invalid_pose_shape(
        self, scan_matcher, sample_map_data, sample_scan_data, sample_search_window
    ):
        """Test match method with invalid pose shape."""
        invalid_pose = np.array([2.0, 2.0, 0.0])  # 1D instead of 2D
        with pytest.raises(ValueError, match="Invalid initial pose"):
            scan_matcher.match(
                sample_map_data, sample_scan_data, invalid_pose, sample_search_window
            )

    def test_match_invalid_search_window_shape(
        self, scan_matcher, sample_map_data, sample_scan_data, sample_pose
    ):
        """Test match method with invalid search window shape."""
        invalid_window = np.array([1.0, 1.0, 0.5])  # 1D instead of 2D
        with pytest.raises(ValueError, match="Invalid search window"):
            scan_matcher.match(
                sample_map_data, sample_scan_data, sample_pose, invalid_window
            )

    def test_build_grid_map(self, scan_matcher, sample_map_data):
        """Test grid map building."""
        grid_map = scan_matcher._build_grid_map(sample_map_data, 0.5)

        assert "distance_map" in grid_map
        assert "resolution" in grid_map
        assert "origin" in grid_map
        assert grid_map["resolution"] == 0.5
        assert grid_map["origin"].shape == (2, 1)
        assert grid_map["distance_map"].ndim == 2

    def test_build_grid_map_single_point(self, scan_matcher):
        """Test grid map building with single point."""
        single_point = np.array([[1.0], [1.0]])
        grid_map = scan_matcher._build_grid_map(single_point, 0.1)

        assert grid_map["distance_map"].shape[0] >= 2
        assert grid_map["distance_map"].shape[1] >= 2

    def test_build_pose_grid(self, scan_matcher):
        """Test pose grid building."""
        dx_vals = np.array([-1, 0, 1])
        dy_vals = np.array([-0.5, 0.5])
        dtheta_vals = np.array([-0.1, 0.1])

        pose_grid = scan_matcher._build_pose_grid(dx_vals, dy_vals, dtheta_vals)

        assert pose_grid.shape == (12, 3)  # 3 * 2 * 2= 12 combinations
        assert pose_grid.dtype == np.float64

    def test_estimate_pose_covariance(self, scan_matcher):
        """Test pose covariance estimation."""
        poses = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        scores = np.array([0.1, 0.2, 0.3, 0.4])

        mean_pose, cov = scan_matcher._estimate_pose_covariance(poses, scores)

        assert mean_pose.shape == (3, 1)
        assert cov.shape == (3, 3)
        assert np.all(np.isfinite(mean_pose))
        assert np.all(np.isfinite(cov))

    def test_keep_high_likelihood(self, scan_matcher):
        """Test high likelihood propagation."""
        # Create mock grid maps
        grid_map_low = {
            "distance_map": np.random.rand(4, 4),
            "resolution": 1.0,
            "origin": np.array([[0.0], [0.0]]),
        }
        grid_map_high = {
            "distance_map": np.random.rand(10, 10),
            "resolution": 0.2,
            "origin": np.array([[0.0], [0.0]]),
        }

        updated_map = scan_matcher._keep_high_likelihood(grid_map_low, grid_map_high)

        assert "distance_map" in updated_map
        assert updated_map["distance_map"].shape == grid_map_low["distance_map"].shape

    def test_search_basic(
        self,
        scan_matcher,
        sample_map_data,
        sample_scan_data,
        sample_pose,
        sample_search_window,
    ):
        """Test basic search functionality."""
        # Create a simple grid map
        grid_map = scan_matcher._build_grid_map(sample_map_data, 0.5)

        best_pose, best_score, mean_pose, cov = scan_matcher._search(
            grid_map,
            sample_scan_data,
            sample_pose,
            sample_search_window.flatten(),
            [0.1, 0.1, 0.1],
        )

        assert best_pose.shape == (3, 1)
        assert isinstance(best_score, float)
        assert mean_pose is None
        assert cov is None

    def test_search_with_covariance(
        self,
        scan_matcher,
        sample_map_data,
        sample_scan_data,
        sample_pose,
        sample_search_window,
    ):
        """Test search with covariance computation."""
        grid_map = scan_matcher._build_grid_map(sample_map_data, 0.5)

        best_pose, best_score, mean_pose, cov = scan_matcher._search(
            grid_map,
            sample_scan_data,
            sample_pose,
            sample_search_window.flatten(),
            [0.1, 0.1, 0.1],
            compute_covariance=True,
        )

        assert best_pose.shape == (3, 1)
        assert isinstance(best_score, float)
        assert mean_pose.shape == (3, 1)
        assert cov.shape == (3, 3)

    def test_match_integration(
        self,
        scan_matcher,
        sample_map_data,
        sample_scan_data,
        sample_pose,
        sample_search_window,
    ):
        """Test complete match integration."""
        best_pose, best_score, mean_pose, cov = scan_matcher.match(
            sample_map_data, sample_scan_data, sample_pose, sample_search_window
        )

        assert best_pose.shape == (3, 1)
        assert isinstance(best_score, float)
        assert mean_pose.shape == (3, 1)
        assert cov.shape == (3, 3)

        # Check that best pose is within search window
        pose_diff = np.abs(best_pose - sample_pose)
        assert pose_diff[0, 0] <= sample_search_window[0, 0] * 2
        assert pose_diff[1, 0] <= sample_search_window[1, 0] * 2
        assert pose_diff[2, 0] <= sample_search_window[2, 0] * 2

    def test_match_edge_cases(self, scan_matcher):
        """Test match method with edge cases."""
        # Test with very small search window
        map_data = np.array([[0, 1, 2], [0, 0, 0]])
        scan_data = np.array([[0.5], [0.5]])
        pose = np.array([[0.5], [0.5], [0.0]])
        search_window = np.array([[0.01], [0.01], [0.01]])

        best_pose, best_score, mean_pose, cov = scan_matcher.match(
            map_data, scan_data, pose, search_window
        )

        assert best_pose.shape == (3, 1)
        assert isinstance(best_score, float)

    def test_match_empty_scan(
        self, scan_matcher, sample_map_data, sample_pose, sample_search_window
    ):
        """Test match method with empty scan."""
        empty_scan = np.array([[], []])

        with pytest.raises(ValueError, match="Invalid scan data. Expected 2D points"):
            scan_matcher.match(
                sample_map_data, empty_scan, sample_pose, sample_search_window
            )

    def test_match_single_point_scan(
        self, scan_matcher, sample_map_data, sample_pose, sample_search_window
    ):
        """Test match method with single point scan."""
        single_point_scan = np.array([[1.0], [1.0]])

        best_pose, best_score, mean_pose, cov = scan_matcher.match(
            sample_map_data, single_point_scan, sample_pose, sample_search_window
        )

        assert best_pose.shape == (3, 1)
        assert isinstance(best_score, float)
