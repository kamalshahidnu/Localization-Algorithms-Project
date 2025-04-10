# algorithms_pf.py
import numpy as np
import pandas as pd
from helper import xy_to_latlon

def run_pf(df: pd.DataFrame, num_particles: int = 100) -> pd.DataFrame:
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
    init_state = np.array([df.loc[0, "x"], df.loc[0, "y"], df.loc[0, "yaw"], df.loc[0, "v"]])
    # Initial covariance (tune as needed)
    cov_init = np.diag([0.5, 0.5, 0.1, 0.5])
    # Sample initial particles from a multivariate normal distribution
    particles = np.random.multivariate_normal(init_state, cov_init, size=num_particles)
    # Initialize uniform particle weights
    weights = np.ones(num_particles) / num_particles

    # List to store state estimates at each timestep
    estimates = []

    # Process noise parameters (tune these parameters as needed)
    sigma_vel_noise = 0.1    # velocity noise standard deviation
    sigma_yaw_noise = 0.01   # yaw noise standard deviation
    sigma_pos_noise = 0.1    # position noise standard deviation

    # Measurement noise parameter (assumed GPS noise, in meters)
    sigma_meas = 1.0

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
            x_new = x + v_new * np.cos(yaw_new) * dt + np.random.normal(0, sigma_pos_noise)
            y_new = y + v_new * np.sin(yaw_new) * dt + np.random.normal(0, sigma_pos_noise)
            particles[j] = np.array([x_new, y_new, yaw_new, v_new])

        # --- Measurement Update ---
        # Assuming GPS provides the current x, y measurements.
        z = np.array([df.loc[i, "x"], df.loc[i, "y"]])
        for j in range(num_particles):
            px, py, _, _ = particles[j]
            # Compute the Euclidean error between particle prediction and measurement.
            error = np.linalg.norm(z - np.array([px, py]))
            # Calculate likelihood based on Gaussian measurement noise.
            weights[j] = np.exp(-0.5 * (error ** 2) / (sigma_meas ** 2))

        # Normalize the weights (adding a small constant to avoid division by zero)
        weights += 1e-300
        weights /= np.sum(weights)

        # --- Resampling ---
        # Resample particles based on the normalized weights using multinomial sampling.
        indices = np.random.choice(np.arange(num_particles), size=num_particles, p=weights)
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
    pf_lat, pf_lon = xy_to_latlon(pf_estimates["pf_x"], pf_estimates["pf_y"], origin_lat, origin_lon)
    pf_estimates["pf_lat"] = pf_lat
    pf_estimates["pf_lon"] = pf_lon
    pf_estimates["timestamp"] = df["timestamp"].values

    return pf_estimates
