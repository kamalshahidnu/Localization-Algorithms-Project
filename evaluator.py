import numpy as np
from helper import xy_to_latlon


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


def compute_haversine_rmse(df, ekf_estimates):
    """
    Compute RMSE (in meters) between GPS lat/lon and EKF-estimated lat/lon.
    """
    lat_ekf = ekf_estimates["ekf_lat"].values
    lon_ekf = ekf_estimates["ekf_lon"].values

    lat_gps = df["lat"].values
    lon_gps = df["lon"].values

    distances = haversine_distance(lat_gps, lon_gps, lat_ekf, lon_ekf)
    rmse = np.sqrt(np.mean(distances**2))

    return rmse

def compute_haversine_rmse_pf(df, pf_estimates):
    """
    Compute RMSE (in meters) between GPS lat/lon and EKF-estimated lat/lon.
    """
    lat_ekf = pf_estimates["pf_lat"].values
    lon_ekf = pf_estimates["pf_lon"].values

    lat_gps = df["lat"].values
    lon_gps = df["lon"].values

    distances = haversine_distance(lat_gps, lon_gps, lat_ekf, lon_ekf)
    rmse = np.sqrt(np.mean(distances**2))

    return rmse
