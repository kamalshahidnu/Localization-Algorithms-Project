import numpy as np
import pandas as pd
import os


def extract_pose_from_oxts(T):
    """Extract the pose information from an OXTS packet."""
    x = T[0, 3]
    y = T[1, 3]
    yaw = np.arctan2(T[1, 0], T[0, 0])  # Extract yaw from rotation matrix
    return x, y, yaw


def verify_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Cast KITTI dataframe columns to appropriate types."""

    # Ensure timestamp is a datetime object (if not already)
    if not np.issubdtype(df["timestamp"].dtype, np.datetime64):
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Explicit float32 for numerical columns (for speed and memory efficiency)
    float_cols = ["x", "y", "yaw", "accel_x", "accel_y", "gyro_z", "lat", "lon", "alt"]
    for col in float_cols:
        df[col] = df[col].astype(np.float32)

    return df


def compute_time_deltas(df: pd.DataFrame) -> pd.Series:
    """Compute dt between consecutive timestamps."""
    dt = pd.Series(
        [0.0]
        + [
            (df["timestamp"][i] - df["timestamp"][i - 1]).total_seconds()
            for i in range(1, len(df))
        ]
    )
    return dt


def compute_velocity_yawrate(df: pd.DataFrame) -> pd.DataFrame:
    """Compute linear velocity and yaw rate from pose."""
    dx = df["x"].diff().fillna(0)
    dy = df["y"].diff().fillna(0)
    dyaw = df["yaw"].diff().fillna(0)
    dt = compute_time_deltas(df).replace(0, np.nan)  # avoid division by zero

    # Linear velocity and yaw rate
    v = np.sqrt(dx**2 + dy**2) / dt
    yaw_rate = dyaw / dt

    v = v.fillna(0)
    yaw_rate = yaw_rate.fillna(0)

    df["v"] = v
    df["yaw_rate"] = yaw_rate
    df["dt"] = dt.fillna(0)

    return df


def compute_lidar_odometry(df: pd.DataFrame) -> pd.DataFrame:
    """Compute relative pose change between consecutive steps (used as pseudo-LiDAR odometry)."""
    df["delta_x"] = df["x"].diff().fillna(0)
    df["delta_y"] = df["y"].diff().fillna(0)
    df["delta_yaw"] = df["yaw"].diff().fillna(0)
    return df


def xy_to_latlon(x, y, origin_lat, origin_lon):
    """
    Converts local x, y (in meters) to latitude and longitude using a flat-earth approximation.
    Parameters:
    - x, y: arrays or floats of local positions
    - origin_lat, origin_lon: origin of local frame (in degrees)
    Returns:
    - lat, lon arrays in degrees
    """
    R = 6378137  # Earth's radius in meters (WGS-84)

    dlat = y / R
    dlon = x / (R * np.cos(np.deg2rad(origin_lat)))

    lat = origin_lat + np.rad2deg(dlat)
    lon = origin_lon + np.rad2deg(dlon)

    return lat, lon


def init_results(data_files):
    """Initialize results dictionaries and plots."""
    estimates = {}
    rmses = {}
    runtimes = {}
    for scenario, (date, drive_no) in data_files.items():
        estimates[scenario] = []
        rmses[scenario] = []
        runtimes[scenario] = []

    return estimates, rmses, runtimes


def init_plots(plots_dir):
    """Initialize plots."""
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)

    trajectories_plot = f"{plots_dir}/trajectories.html"
    rmses_plot = f"{plots_dir}/rmse_bars.html"
    runtimes_plot = f"{plots_dir}/runtimes.html"

    if os.path.exists(trajectories_plot):
        os.remove(trajectories_plot)
    if os.path.exists(rmses_plot):
        os.remove(rmses_plot)
    if os.path.exists(runtimes_plot):
        os.remove(runtimes_plot)

    return trajectories_plot, rmses_plot, runtimes_plot
