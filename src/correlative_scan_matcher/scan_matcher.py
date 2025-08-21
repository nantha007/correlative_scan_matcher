"""
A simple implementation of the correlative scan matcher based on the paper:
"Real-Time Correlative Scan Matching" by Olson

Author
------
Nantha Kumar Sunder
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from correlative_scan_matcher.utils import transform_scan


class ScanMatcher:
    """
    A simple implementation of the correlative scan matcher.

    Parameters
    ----------
    resolution_low : float
        Resolution of the low-resolution grid map.
    resolution_high : float
        Resolution of the high-resolution grid map.

    Attributes
    ----------
    resolution_low : float
        Resolution of the low-resolution grid map.
    resolution_high : float
        Resolution of the high-resolution grid map.
    """

    def __init__(self, resolution_low, resolution_high):
        self.resolution_low = resolution_low
        self.resolution_high = resolution_high

    ###########################################################################
    # Public Methods                                                          #
    ###########################################################################

    def match(self, map_point_cloud, scan, initial_pose, search_window):
        """
        Two-level matching algorithm using a coarse-to-fine approach.
        First performs a coarse search on low-resolution grid map,
        then refines the result with a fine search on high-resolution grid map.

        Parameters
        ----------
        map_point_cloud : numpy array
            Map data with shape (2, N).
        scan : numpy array
            Scan points with shape (2, N).
        initial_pose : numpy array
            Initial pose estimate with shape (3, 1).
        search_window : numpy array
            Boundaries of search with shape (3, 1).

        Returns
        -------
        best_pose : numpy array
            Best pose found with shape (3, 1).
        best_score : float
            Score of the best pose.
        mean_pose : numpy array
            Mean pose with shape (3, 1).
        cov : numpy array
            Covariance matrix with shape (3, 3).
        """

        if map_point_cloud.shape[0] != 2 or map_point_cloud.shape[1] == 0:
            raise ValueError("Invalid map point cloud. Expected 2D points")

        if scan.shape[0] != 2 or scan.shape[1] == 0: 
            raise ValueError("Invalid scan data. Expected 2D points")

        if initial_pose.shape != (3, 1):
            raise ValueError("Invalid initial pose. Expected (x, y, theta) values")
        
        if search_window.shape != (3, 1):
            raise ValueError("Invalid search window. Expected (x, y, theta) values")

        # Build grid map with two resolutions
        grid_map_low = self._build_grid_map(map_point_cloud, self.resolution_low)
        grid_map_high = self._build_grid_map(map_point_cloud, self.resolution_high)

        # Maintain log likelihood of low resolution grid map and keep it as the upper bound
        grid_map_low = self._keep_high_likelihood(grid_map_low, grid_map_high)

        factor = 10
        # Extract search parameters
        search_x = search_window[0][0]
        search_y = search_window[1][0]
        search_theta = search_window[2][0]

        # Define the coarse search resolution
        coarse_x_res = search_x / factor
        coarse_y_res = search_y / factor
        coarse_theta_res = search_theta / factor

        # Perform coarse search
        coarse_best_pose, _, _, _ = self._search(
            grid_map_low,
            scan,
            initial_pose,
            [search_x, search_y, search_theta],
            [coarse_x_res, coarse_y_res, coarse_theta_res],
        )

        # Define fine search window around coarse best pose
        fine_search_x = coarse_x_res
        fine_search_y = coarse_y_res
        fine_search_theta = coarse_theta_res

        # Define fine search resolution
        fine_x_res = fine_search_x / factor
        fine_y_res = fine_search_y / factor
        fine_theta_res = fine_search_theta / factor

        # Perform fine search
        fine_best_pose, fine_best_score, mean_pose, cov = self._search(
            grid_map_high,
            scan,
            coarse_best_pose,
            [fine_search_x, fine_search_y, fine_search_theta],
            [fine_x_res, fine_y_res, fine_theta_res],
            compute_covariance=True,
        )

        return fine_best_pose, fine_best_score, mean_pose, cov

    ###########################################################################
    # Private Methods                                                         #
    ###########################################################################

    def _build_grid_map(self, map_point_cloud, resolution):
        """
        Build occupancy grid map with given scan points and resolution.

        Parameters
        ----------
        map_point_cloud : numpy array
            Scan points with shape (2, N).
        resolution : float
            Resolution of the grid map.

        Returns
        -------
        grid_map : dict
            Grid map with the following keys:
            - points: 2xN numpy array
            - distance_map: 2d numpy matrix
            - resolution: float
            - origin: 2x1 numpy array
            - max_xy: 2x1 numpy array
        """

        # Grid size
        min_xy = np.min(map_point_cloud, axis=1).reshape(2, 1)
        max_xy = np.max(map_point_cloud, axis=1).reshape(2, 1) + 1

        # Ensure numerical stability
        if np.any(max_xy - min_xy < 1e-6):
            max_xy = min_xy + 1.0

        num_grid = np.floor((max_xy - min_xy) / resolution).astype(int)

        # Ensure minimum grid size
        num_grid = np.maximum(num_grid, 2)

        # Move to the corner
        grid_coords_cartesian = np.round((map_point_cloud - min_xy) / resolution).astype(
            int
        )

        # Convert x y index to linear indexing
        height = num_grid[1, 0]
        width = num_grid[0, 0]
        idx_x = grid_coords_cartesian[0, :]
        idx_y_cartesian = grid_coords_cartesian[1, :]
        idx_y = (
            height - 1 - idx_y_cartesian
        )  # Convert to numpy row index (origin top-left)

        # Create grid with original point at left-bottom corner
        grid = np.zeros((num_grid[1, 0], num_grid[0, 0]), dtype=bool)

        # Make sure indices are within bounds
        valid_idx = (idx_x >= 0) & (idx_x < width) & (idx_y >= 0) & (idx_y < height)

        if np.any(valid_idx):
            grid[idx_y[valid_idx], idx_x[valid_idx]] = True

        # Calculate log likelihood
        distance_map = distance_transform_edt(~grid)
        distance_map = np.minimum(distance_map, 10)
        # Avoid division by zero
        max_val = np.max(distance_map)
        if max_val > 0:
            distance_map = distance_map / max_val

        return {
            "distance_map": distance_map,
            "resolution": resolution,
            "origin": min_xy
        }

    def _build_pose_grid(self, dx_vals, dy_vals, dtheta_vals):
        """
        Build a grid of poses.

        Parameters
        ----------
        dx_vals : numpy array
            Range of x values
        dy_vals: numpy array
            Range of y values
        dtheta_vals: numpy array
            Range of theta values

        Returns
        -------
        xi_grid : numpy array
            Grid of poses with shape (N, 3).
        """
        dx, dy, dtheta = np.meshgrid(dx_vals, dy_vals, dtheta_vals, indexing="ij")
        xi_grid = np.stack([dx, dy, dtheta], axis=-1).reshape(-1, 3)  # shape (N, 3)
        return xi_grid

    def _estimate_pose_covariance(self, poses, scores):
        """
        Estimate the covariance of the poses.

        Parameters
        ----------
        poses: numpy array
            Grid of poses with shape (N, 3)
        scores: numpy array
            Scores of the poses with shape (N,)

        Returns
        -------
        mean_pose : numpy array
            Mean pose with shape (3,)
        cov: numpy array
            Covariance matrix with shape (3, 3)
        """
        weights = np.exp(-np.array(scores))
        weights = weights / weights.sum()

        # Calculate weighted mean of absolute poses
        mean_pose = np.sum(poses * weights[:, None], axis=0)

        # Calculate covariance matrix
        diffs = poses - mean_pose
        cov = (weights[:, None, None] * np.einsum("ni,nj->nij", diffs, diffs)).sum(
            axis=0
        )

        return mean_pose.reshape(3, 1), cov

    def _keep_high_likelihood(self, grid_map_low, grid_map_high):
        """
        Maintain log likelihood of low resolution grid map and keep it as the upper bound.
        This function propagates information from the high-resolution map to the low-resolution map.

        Parameters
        ----------
        grid_map_low : numpy array
            Low resolution grid map.
        grid_map_high : numpy array
            High resolution grid map.

        Returns
        -------
        Updated low resolution grid map with combined likelihoods.
        """
        # Get key parameters
        low_res = grid_map_low["resolution"]
        high_res = grid_map_high["resolution"]

        # Calculate ratio between resolutions
        ratio = int(np.round(low_res / high_res))

        # Get dimensions
        low_height, low_width = grid_map_low["distance_map"].shape
        high_height, high_width = grid_map_high["distance_map"].shape

        # Create a downsampled version of the high-resolution map
        downsampled_high = np.zeros_like(grid_map_low["distance_map"])

        # Calculate the shift in grid origins
        origin_shift = np.round(
            (grid_map_low["origin"] - grid_map_high["origin"]) / low_res
        ).astype(int)

        # Loop over the cells in the low-resolution grid
        for i in range(low_height):
            for j in range(low_width):
                # Calculate the corresponding region in the high-resolution map
                high_i_start = i * ratio + origin_shift[1, 0]
                high_j_start = j * ratio + origin_shift[0, 0]

                # Make sure the indices are within bounds
                if (
                    high_i_start >= 0
                    and high_i_start < high_height
                    and high_j_start >= 0
                    and high_j_start < high_width
                ):
                    # Define the region in the high-resolution map
                    high_i_end = min(high_i_start + ratio, high_height)
                    high_j_end = min(high_j_start + ratio, high_width)

                    # Extract the region
                    region = grid_map_high["distance_map"][
                        high_i_start:high_i_end, high_j_start:high_j_end
                    ]

                    # Take the maximum likelihood value from the region
                    if region.size > 0:
                        downsampled_high[i, j] = np.max(region)

        # Combine the maps - taking the maximum of the two likelihoods
        combined_likelihood = np.maximum(grid_map_low["distance_map"], downsampled_high)

        # Create the updated grid map
        updated_map = grid_map_low.copy()
        updated_map["distance_map"] = combined_likelihood

        return updated_map

    def _search(
        self,
        grid,
        scan,
        initial_pose,
        search_window,
        res_array,
        compute_covariance=False,
    ):
        """
        Search for the best pose in the grid map.

        Parameters
        ----------
        grid : dict
            Grid map with the following keys:
            - distance_map : numpy array
            - resolution : float
            - origin : numpy array
        scan : numpy array
            Scan points with shape (2, N).
        initial_pose : numpy array
            Initial pose with shape (3, 1).
        search_window : numpy array
            Search window with shape (3, 1).
        res_array : numpy array
            Resolution array with shape (3, 1).
        compute_covariance : bool
            Whether to compute the covariance of the poses.

        Returns
        -------
        best_pose : numpy array
            Best pose with shape (3, 1).
        best_score : float
            Score of the best pose.
        mean_pose : numpy array
            Mean pose with shape (3, 1).
        cov : numpy array
            Covariance matrix with shape (3, 3).
        """
        # Define the coarse search grid
        x_range = np.arange(
            -search_window[0], search_window[0] + res_array[0], res_array[0]
        )
        y_range = np.arange(
            -search_window[1], search_window[1] + res_array[1], res_array[1]
        )
        theta_range = np.arange(
            -search_window[2], search_window[2] + res_array[2], res_array[2]
        )
        pose_grid = self._build_pose_grid(x_range, y_range, theta_range)
        # Initialize best score and pose for search
        best_score = float("inf")
        best_pose = initial_pose.copy()
        scores = []
        candidate_poses = []

        # Define the search resolution
        lookup_table = grid["distance_map"]
        resolution = grid["resolution"]
        origin = grid["origin"]
        for pose in pose_grid:
            dx, dy, dtheta = pose[0], pose[1], pose[2]

            # Create candidate pose
            candidate_pose = initial_pose.copy()
            candidate_pose[0] += dx
            candidate_pose[1] += dy
            candidate_pose[2] += dtheta

            # Transform scan using candidate pose
            transformed_scan = transform_scan(scan, candidate_pose)

            # Convert to grid coordinates
            grid_coords = np.round((transformed_scan - origin) / resolution).astype(int)
            grid_x = grid_coords[0, :]
            grid_y = grid_coords[1, :]

            height = lookup_table.shape[0]
            width = lookup_table.shape[1]
            grid_y = height - 1 - grid_y  # Convert to numpy row index

            # Filter valid coordinates
            valid = (grid_x >= 0) & (grid_x < width) & (grid_y >= 0) & (grid_y < height)

            if not np.any(valid):
                continue

            # Calculate score
            valid_grid_x = grid_x[valid]
            valid_grid_y = grid_y[valid]

            point_scores = lookup_table[valid_grid_y, valid_grid_x]
            score = np.sum(point_scores)

            # Normalize by number of points
            score = score / np.sum(valid)

            scores.append(score)
            candidate_poses.append(candidate_pose)

            # Keep best score
            if score < best_score:
                best_score = score
                best_pose = candidate_pose.copy()

        if compute_covariance:
            mean_pose, cov = self._estimate_pose_covariance(
                np.array(candidate_poses).reshape(-1, 3), np.array(scores)
            )
            return best_pose, best_score, mean_pose, cov
        else:
            return best_pose, best_score, None, None
