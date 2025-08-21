"""
Example implementation of using the correlative_scan_matcher.

Author
------
Nantha Kumar Sunder
"""

import numpy as np
import time
import matplotlib.pyplot as plt

from correlative_scan_matcher.scan_matcher import ScanMatcher
from correlative_scan_matcher.utils import transform_scan
from parser import parse_dataset


MOVEMENT_THRESHOLD = 0.6
ANGLE_THRESHOLD = np.deg2rad(30)
DATASET_PATH = "example/data/intel.clf"


def check_movement_threshold(current_odom_pose, last_odom_pose):
    """
    Check if the movement is greater than the threshold.

    Parameters
    ----------
    current_odom_pose : numpy array
        Current odom pose
    last_odom_pose : numpy array
        Last odom pose

    Returns
    -------
    is_movement: bool
        True if the movement is greater than the threshold, False otherwise
    """
    linear_movement = np.linalg.norm(current_odom_pose[:2] - last_odom_pose[:2])
    angular_movement = np.abs(current_odom_pose[2] - last_odom_pose[2])

    return linear_movement > MOVEMENT_THRESHOLD or angular_movement > ANGLE_THRESHOLD


def visualization(map_data, scan, pose, traj, fig=None):
    """
    Visualize the registration result.

    Parameters
    ----------
    map_data : numpy array
        Map data with shape (2, N)
    scan : numpy array
        Scan points with shape (2, N)
    pose : numpy array
        Pose with shape (3, 1)
    traj : numpy array
        Trajectory with shape (3, N)
    fig : matplotlib figure
        Figure object

    Returns
    -------
    fig : matplotlib figure
        Figure object
    """

    try:
        if fig is None:
            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111)
        else:
            plt.figure(fig.number)
            ax = plt.gca()
            ax.clear()

        # Plot map points
        if map_data.shape[1] > 0:
            ax.plot(map_data[0, :], map_data[1, :], "k.", label="source")

        # Plot trajectory as a colored line
        if traj.shape[1] > 0:
            # Plot the trajectory path with a color gradient to show progress
            points = np.array([traj[0, :], traj[1, :]]).T

            # Create line segments for colored line
            segments = np.array([points[:-1], points[1:]]).transpose(1, 0, 2)
            lc = plt.matplotlib.collections.LineCollection(
                segments,
                cmap=plt.cm.viridis,
                norm=plt.Normalize(0, len(segments)),
                linewidth=2,
            )
            lc.set_array(np.arange(len(segments)))
            line = ax.add_collection(lc)

            # Plot small points along trajectory
            ax.plot(
                traj[0, :], traj[1, :], "o", color="darkblue", markersize=2, alpha=0.5
            )

            # Only show orientation for the last position in the trajectory
            if traj.shape[1] > 1:
                last_idx = traj.shape[1] - 1
                last_x, last_y = traj[0, last_idx], traj[1, last_idx]
                last_theta = traj[2, last_idx]
                dx_last = last_x + 0.5 * np.cos(last_theta)
                dy_last = last_y + 0.5 * np.sin(last_theta)
                ax.plot([last_x, dx_last], [last_y, dy_last], "k-", linewidth=1.5)
                ax.plot(last_x, last_y, "k.", markersize=5, markerfacecolor="darkblue")

        # Plot current pose
        dx1 = pose[0] + 1 * np.cos(pose[2])
        dy1 = pose[1] + 1 * np.sin(pose[2])
        ax.plot([pose[0], dx1], [pose[1], dy1], "b-", linewidth=1.2)
        ax.plot(pose[0], pose[1], "bo", markersize=4, markerfacecolor="r")

        # Plot scan
        if scan.shape[1] > 0:
            # Plot transformed scan
            real_scan = transform_scan(scan, pose)
            ax.plot(real_scan[0, :], real_scan[1, :], "g.", label="current")

        ax.set_title("2-Level CSM")

        ax.legend()
        ax.set_aspect("equal")
        ax.tick_params(labelsize=12)
        plt.draw()

        return fig
    except Exception as e:
        print(f"Error in visualization: {e}")
        if fig is None:
            return plt.figure()
        return fig


def main():
    # Load scan
    dataset = parse_dataset(DATASET_PATH)

    # Map parameters
    scan_matcher = ScanMatcher(0.1, 0.05)

    # Scan matching parameters
    search_window = np.array([1, 1, np.deg2rad(45)]).reshape(
        3, 1
    )  # Pose searching boundary

    current_pose = np.zeros((3, 1))
    traj = current_pose.copy()

    total_steps = len(dataset)
    print(f"Total number of scans: {total_steps}")
    start_id = 0
    fig = None
    last_odom_pose = np.zeros(3)

    for idx in range(total_steps):
        # Get current scan and odom pose
        current_scan = dataset[idx]["scan"]
        current_odom_pose = dataset[idx]["pose"]

        # Initialize the map
        if idx == start_id:
            map_data = transform_scan(current_scan, current_pose)
            continue

        # Check if the movement is greater than the threshold
        if not check_movement_threshold(current_odom_pose, last_odom_pose):
            continue

        last_odom_pose = current_odom_pose.copy()

        # Scan matching
        print(f"Processing scan: {idx}")
        start_time = time.time()
        current_pose, _, mean_pose, _ = scan_matcher.match(
            map_data,
            current_scan,
            current_pose.copy(),
            search_window,
        )
        end_time = time.time()
        print(f"Matching time: {end_time - start_time:.5f} seconds")

        # Visualization
        fig = visualization(map_data, current_scan, current_pose, traj, fig)
        plt.pause(0.01)
        traj = np.hstack((traj, current_pose))

        # Update the map
        transformed_scan = transform_scan(current_scan, current_pose)
        map_data = np.hstack((map_data, transformed_scan))

    plt.show()


if __name__ == "__main__":
    main()
