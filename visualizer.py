from turtle import title
import matplotlib.pyplot as plt
import pandas as pd


def plot_trajectories(df: pd.DataFrame, estimates: pd.DataFrame, algorithm: str):
    """
    Plots the GPS trajectory from KITTI vs estimated trajectory.

    Parameters:
    - df: pandas DataFrame with columns 'lat', 'lon' (GPS ground truth)
    - estimates: pandas DataFrame with columns containing estimates of 'lat', 'lon'
    """

    if algorithm == "ekf":
        lon_col = "ekf_lon"
        lat_col = "ekf_lat"
        title = "EKF Trajectory vs GPS (Lat/Lon)"
        label = "EKF Estimated"
    elif algorithm == "pf":
        lon_col = "pf_lon"
        lat_col = "pf_lat"
        title = "PF Trajectory vs GPS (Lat/Lon)"
        label = "PF Estimated"

    plt.figure(figsize=(10, 6))
    plt.plot(
        df["lon"], df["lat"], label="GPS (Ground Truth)", linestyle="--", color="blue"
    )
    plt.plot(
        estimates[lon_col],
        estimates[lat_col],
        label=label,
        linestyle="-",
        color="red",
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(title)
    plt.legend()
    plt.axis("equal")
    plt.grid(True)
    plt.tight_layout()
