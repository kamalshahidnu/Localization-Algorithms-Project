import matplotlib.pyplot as plt
import pandas as pd


def plot_trajectories(df: pd.DataFrame, ekf_estimates: pd.DataFrame):
    """
    Plots the GPS trajectory from KITTI vs EKF estimated trajectory.

    Parameters:
    - df: pandas DataFrame with columns 'lat', 'lon' (GPS ground truth)
    - ekf_estimates: pandas DataFrame with columns containing EKF estimates of 'ekf_lat', 'ekf_lon'
    """

    plt.figure(figsize=(10, 6))
    plt.plot(
        df["lon"], df["lat"], label="GPS (Ground Truth)", linestyle="--", color="blue"
    )
    plt.plot(
        ekf_estimates["ekf_lon"], ekf_estimates["ekf_lat"], label="EKF Estimated", linestyle="-", color="red"
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("EKF Trajectory vs GPS (Lat/Lon)")
    plt.legend()
    plt.axis("equal")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
