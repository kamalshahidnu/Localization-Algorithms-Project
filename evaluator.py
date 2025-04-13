import numpy as np
import pandas as pd


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Compute the great-circle distance between two points (in degrees) using the Haversine formula.
    Returns distance in meters.
    """
    R = 6371000  # Earth radius in meters

    phi1 = np.deg2rad(lat1)
    phi2 = np.deg2rad(lat2)
    dphi = np.deg2rad(lat2 - lat1)
    dlambda = np.deg2rad(lon2 - lon1)

    a = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    )

    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c  # in meters


def compute_haversine_rmse(
    df: pd.DataFrame, ekf_estimates: pd.DataFrame, algorithm: str
) -> float:
    """
    Compute RMSE (in meters) between GPS lat/lon and EKF-estimated lat/lon.
    """
    if algorithm == "ekf":
        lon_col = "ekf_lon"
        lat_col = "ekf_lat"
    elif algorithm == "pf":
        lon_col = "pf_lon"
        lat_col = "pf_lat"

    lat_pred = ekf_estimates[lat_col].values
    lon_pred = ekf_estimates[lon_col].values

    lat_gps = df["lat"].values
    lon_gps = df["lon"].values

    distances = haversine_distance(lat_gps, lon_gps, lat_pred, lon_pred)
    rmse = np.sqrt(np.mean(distances**2))

    print(f"{algorithm.upper()} RMSE: {rmse:.2f} meters")

    return rmse
