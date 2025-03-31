# Comparative Study of Localization Algorithms

This project presents a comparative analysis of four prominent localization algorithms used in autonomous driving and robotics:

- Extended Kalman Filter (EKF)
- Unscented Kalman Filter (UKF)
- Particle Filter (PF)
- Factor Graph-based SLAM (using GTSAM)

The objective is to evaluate their performance on real-world data from the KITTI dataset, which includes sensor measurements such as GPS, IMU, and LiDAR.

### File Descriptions

**`data.py`**  
Loads and preprocesses the KITTI dataset using `pykitti`. It extracts pose, IMU, and GPS data, computes velocity and yaw rate, and outputs a cleaned DataFrame.

**`helper.py`**  
Includes utility functions for:

- Extracting pose from transformation matrices
- Converting between local and geographic coordinates
- Computing time deltas, velocities, and relative odometry

**`algorithms.py`**  
Implements the various algorithms and provides estimates in terms of longitude and latitudes.

**`visualizer.py`**  
Plots the estimated trajectory from algorithm estimates and ground truth GPS trajectory on a lat/lon map using matplotlib.

**`evaluator.py`**  
Calculates Haversine RMSE between the estimated positions and ground truth GPS coordinates, reporting accuracy in meters.

**`run.py`**  
Main script to:

1. Load data
2. Preprocess data
3. Run the EKF algorithm
4. Evaluate performance
5. Visualize trajectories

### To install dependencies

`pip install numpy pandas pykitti matplotlib`

### Acquiring Data

The dataset used in this project is the KITTI dataset which you can get here: https://www.cvlibs.net/datasets/kitti/raw_data.php

Download any of the "synced+rectified data" and unzip it. Also download and unzip "calibration" data and place it inside the previously downloaded and unzipped folder.
