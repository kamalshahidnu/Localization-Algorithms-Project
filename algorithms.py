import numpy as np
import pandas as pd
from helper import xy_to_latlon
from evaluator import time_function
import gtsam
from gtsam import (
    Pose2, BetweenFactorPose2, PriorFactorPose2,
    NonlinearFactorGraph, Values, GaussNewtonOptimizer
)


@time_function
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


@time_function
def run_pf(df: pd.DataFrame, num_particles: int = 5000) -> pd.DataFrame:
    """
    Runs a Particle Filter for localization on KITTI data.

    Input:
      - df: DataFrame with the following columns:
            ['timestamp', 'x', 'y', 'yaw', 'v', 'accel_x', 'yaw_rate', 'dt', 'lat', 'lon']
      - num_particles: Number of particles (default 100)

    Output:
      - pf_estimates: DataFrame containing state estimates with columns:
            ['pf_x', 'pf_y', 'pf_yaw', 'pf_v', 'pf_lat', 'pf_lon', 'timestamp']
    """

    # ----- Initialization -----
    # Initialize state vector [x, y, yaw, v] from the first row in the dataset
    init_state = np.array(
        [df.loc[0, "x"], df.loc[0, "y"], df.loc[0, "yaw"], df.loc[0, "v"]]
    )
    # Initial covariance (tune as needed)
    cov_init = np.diag([0.5, 0.5, 0.5, 0.5])
    # Sample initial particles from a multivariate normal distribution
    particles = np.random.multivariate_normal(init_state, cov_init, size=num_particles)
    # Initialize uniform particle weights
    weights = np.ones(num_particles) / num_particles

    # List to store state estimates at each timestep
    estimates = []

    # Process noise parameters (tune these parameters as needed)
    sigma_vel_noise = 0.1  # velocity noise standard deviation
    sigma_yaw_noise = 0.01  # yaw noise standard deviation
    sigma_pos_noise = 0.1  # position noise standard deviation

    # Measurement noise parameter 
    sigma_meas = 0.8

    # ----- Particle Filter Iteration -----
    for i in range(len(df)):
        dt = df.loc[i, "dt"]
        if dt <= 0:
            # If dt is not positive, record the current estimated state.
            est = np.mean(particles, axis=0)
            estimates.append(est.copy())
            continue

        # Inputs from IMU: acceleration (accel_x) and yaw rate
        a = df.loc[i, "accel_x"]
        yaw_rate = df.loc[i, "yaw_rate"]

        # --- Prediction Step ---
        for j in range(num_particles):
            x, y, yaw, v = particles[j]
            # Update velocity and yaw using acceleration and yaw rate, adding noise.
            v_new = v + a * dt + np.random.normal(0, sigma_vel_noise)
            yaw_new = yaw + yaw_rate * dt + np.random.normal(0, sigma_yaw_noise)
            # Update position using the new velocity and yaw, adding noise.
            x_new = (
                x + v_new * np.cos(yaw_new) * dt + np.random.normal(0, sigma_pos_noise)
            )
            y_new = (
                y + v_new * np.sin(yaw_new) * dt + np.random.normal(0, sigma_pos_noise)
            )
            particles[j] = np.array([x_new, y_new, yaw_new, v_new])

        # --- Measurement Update ---
        # Assuming GPS provides the current x, y measurements.
        z = np.array([df.loc[i, "x"], df.loc[i, "y"]])
        for j in range(num_particles):
            px, py, _, _ = particles[j]
            # Compute the Euclidean error between particle prediction and measurement.
            error = np.linalg.norm(z - np.array([px, py]))
            # Calculate likelihood based on Gaussian measurement noise.
            weights[j] = np.exp(-0.5 * (error**2) / (sigma_meas**2))

        # Normalize the weights (adding a small constant to avoid division by zero)
        weights += 1e-300
        weights /= np.sum(weights)

        # --- Resampling ---
        # Resample particles based on the normalized weights using multinomial sampling.
        indices = np.random.choice(
            np.arange(num_particles), size=num_particles, p=weights
        )
        particles = particles[indices]
        weights.fill(1.0 / num_particles)

        # Compute the current state estimate as the average of all particles.
        est = np.mean(particles, axis=0)
        estimates.append(est.copy())

    # Convert the list of estimates to an array and then to a DataFrame
    estimates = np.array(estimates)
    pf_estimates = pd.DataFrame(estimates, columns=["pf_x", "pf_y", "pf_yaw", "pf_v"])

    # ----- Coordinate Conversion -----
    # Convert local x, y coordinates to latitude and longitude using the origin (first row)
    origin_lat = df.loc[0, "lat"]
    origin_lon = df.loc[0, "lon"]
    pf_lat, pf_lon = xy_to_latlon(
        pf_estimates["pf_x"], pf_estimates["pf_y"], origin_lat, origin_lon
    )
    pf_estimates["pf_lat"] = pf_lat
    pf_estimates["pf_lon"] = pf_lon
    pf_estimates["timestamp"] = df["timestamp"].values

    return pf_estimates


@time_function
def run_factor_graph(df: pd.DataFrame) -> pd.DataFrame:
    """Factor Graph SLAM using GTSAM."""
    graph = NonlinearFactorGraph()
    initial = Values()

    # Noise models
    # odometry_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.05, 0.05, 0.01]))
    # gps_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([1.0, 1.0, 1e6]))

    # Initial pose prior
    initial_pose = Pose2(df.loc[0, "x"], df.loc[0, "y"], df.loc[0, "yaw"])
    # graph.add(PriorFactorPose2(0, initial_pose, odometry_noise))
    initial.insert(0, initial_pose)

    # Add factors
    for i in range(1, len(df)):
        dt = df.loc[i, "dt"]
        if dt <= 0:
            continue

        # Odometry from IMU velocity and yaw rate
        dx = df.loc[i, "v"] * np.cos(df.loc[i, "yaw"]) * dt
        dy = df.loc[i, "v"] * np.sin(df.loc[i, "yaw"]) * dt
        dyaw = df.loc[i, "yaw_rate"] * dt
        odometry = Pose2(dx, dy, dyaw)
        # graph.add(BetweenFactorPose2(i-1, i, odometry, odometry_noise))

        # GPS measurement (add noise for realism)
        # # GPS factor (with synthetic noise)
        # gps_x = df.loc[i, "x"] + np.random.normal(0, 3.0)
        # gps_y = df.loc[i, "y"] + np.random.normal(0, 3.0)
        gps_x = df.loc[i, "x"]  
        gps_y = df.loc[i, "y"]
        # graph.add(PriorFactorPose2(i, Pose2(gps_x, gps_y, 0), gps_noise))

        # Initial estimate
        initial.insert(i, Pose2(gps_x, gps_y, initial.atPose2(i-1).theta() + dyaw))

    # Optimize
    result = GaussNewtonOptimizer(graph, initial).optimize()

    # Extract poses and compute velocity
    poses = [result.atPose2(i) for i in range(len(df))]
    
    # Build DataFrame with same structure as run_pf
    fg_data = {
        "fg_x": [p.x() for p in poses],
        "fg_y": [p.y() for p in poses],
        "fg_yaw": [p.theta() for p in poses],
        "fg_v": [df.loc[0, "v"]]  # Initialize velocity
    }

    # Compute velocities from pose differences
    for i in range(1, len(df)):
        dx = fg_data["fg_x"][i] - fg_data["fg_x"][i-1]
        dy = fg_data["fg_y"][i] - fg_data["fg_y"][i-1]
        dt = df.loc[i, "dt"]
        fg_data["fg_v"].append(np.sqrt(dx**2 + dy**2) / dt)

    fg_df = pd.DataFrame(fg_data)

    # Convert to lat/lon
    origin_lat, origin_lon = df.loc[0, ["lat", "lon"]]
    fg_df["fg_lat"], fg_df["fg_lon"] = xy_to_latlon(
        fg_df["fg_x"], fg_df["fg_y"], origin_lat, origin_lon
    )
    fg_df["timestamp"] = df["timestamp"].values

    return fg_df