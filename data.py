import numpy as np
import pykitti
import pandas as pd
from helper import (
    extract_pose_from_oxts,
    verify_data_types,
    compute_velocity_yawrate,
    compute_lidar_odometry,
)

BASEDIR = "2011_09_26_drive_0005_sync"
DATE = "2011_09_26"  # Just an example date
DRIVE = "0005"  # Choose a sequence with GPS + IMU + LiDAR


def load_data(
    basedir: str = BASEDIR, date: str = DATE, drive: str = DRIVE
) -> pykitti.raw:
    """Load the raw data from pykitti dataset."""
    dataset = pykitti.raw(basedir, date, drive)
    return dataset


def preprocess(dataset: pykitti.raw, save: False) -> pd.DataFrame:
    """Preprocess the OXTS data and make a DataFrame."""

    # Extract sensor data
    oxts = dataset.oxts  # Contains IMU and GPS data
    timestamps = dataset.timestamps

    # Extract the pose, IMU and GPS data
    poses = np.array([extract_pose_from_oxts(o.T_w_imu) for o in oxts])
    imu_data = np.array([[o.packet.ax, o.packet.ay, o.packet.wz] for o in oxts])
    gps_data = np.array([[o.packet.lat, o.packet.lon, o.packet.alt] for o in oxts])

    # Create a DataFrame
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "x": poses[:, 0],
            "y": poses[:, 1],
            "yaw": poses[:, 2],
            "accel_x": imu_data[:, 0],
            "accel_y": imu_data[:, 1],
            "gyro_z": imu_data[:, 2],
            "lat": gps_data[:, 0],
            "lon": gps_data[:, 1],
            "alt": gps_data[:, 2],
        }
    )

    df = verify_data_types(df)
    df = df.sort_values(by="timestamp").reset_index(drop=True)

    df = compute_velocity_yawrate(df)
    df = compute_lidar_odometry(df)

    print("Sample cleaned data:")
    print(df.head())

    if save:
        df.to_csv(f"kitti_cleaned_data_{DATE}_{DRIVE}.csv", index=False)

    return df


if __name__ == "__main__":
    dataset = load_data()
    df = preprocess(dataset, save=True)
