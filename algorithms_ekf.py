import numpy as np
import pandas as pd
from helper import xy_to_latlon


def run_ekf(df: pd.DataFrame) -> pd.DataFrame:
    """Run an EKF using IMU and GPS data from the cleaned KITTI dataset.

    Parameters:
    - df: pandas DataFrame with columns ['x', 'y', 'yaw', 'v', 'accel_x', 'yaw_rate', 'dt']
    Returns:
    ekf_estimates: pandas DataFrame with columns containing EKF estimates of [ekf_x, ekf_y, ekf_yaw, ekf_v, ekf_lat, ekf_lon]
    """

    # Initial state: [x, y, yaw, velocity]
    x_est = np.array([df.loc[0, "x"], df.loc[0, "y"], df.loc[0, "yaw"], df.loc[0, "v"]])

    # Initial covariance matrix
    P_est = np.eye(4) * 0.1

    # Process noise covariance (tune as needed)
    Q = np.diag([0.05, 0.05, 0.01, 0.1])  # motion model uncertainty

    # Measurement noise covariance (GPS noise)
    R = np.diag([1.0, 1.0])  # GPS position noise

    # Results storage
    estimates = []

    for i in range(len(df)):
        dt = df.loc[i, "dt"]
        if dt <= 0:
            estimates.append(x_est.copy())
            continue

        # Input from IMU
        a = df.loc[i, "accel_x"]
        yaw_rate = df.loc[i, "yaw_rate"]

        # ----- PREDICTION STEP -----
        x, y, yaw, v = x_est
        yaw += yaw_rate * dt
        v += a * dt
        x += v * np.cos(yaw) * dt
        y += v * np.sin(yaw) * dt

        x_pred = np.array([x, y, yaw, v])

        # Jacobian of motion model (F)
        F = np.eye(4)
        F[0, 2] = -v * np.sin(yaw) * dt
        F[0, 3] = np.cos(yaw) * dt
        F[1, 2] = v * np.cos(yaw) * dt
        F[1, 3] = np.sin(yaw) * dt
        F[2, 2] = 1
        F[3, 3] = 1

        # Covariance prediction
        P_pred = F @ P_est @ F.T + Q

        # ----- UPDATE STEP -----
        z = np.array([df.loc[i, "x"], df.loc[i, "y"]])  # GPS measurement
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
        y_residual = z - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)

        x_est = x_pred + K @ y_residual
        P_est = (np.eye(4) - K @ H) @ P_pred

        estimates.append(x_est.copy())

    # Convert estimates into a DataFrame
    ekf_estimates = pd.DataFrame(
        estimates, columns=["ekf_x", "ekf_y", "ekf_yaw", "ekf_v"]
    )

    # Adding ekf lat/lon estimates
    origin_lat = df.loc[0, "lat"]
    origin_lon = df.loc[0, "lon"]
    ekf_lat, ekf_lon = xy_to_latlon(
        ekf_estimates["ekf_x"], ekf_estimates["ekf_y"], origin_lat, origin_lon
    )
    ekf_estimates["ekf_lat"] = ekf_lat
    ekf_estimates["ekf_lon"] = ekf_lon
    ekf_estimates["timestamp"] = df["timestamp"].values

    return ekf_estimates
