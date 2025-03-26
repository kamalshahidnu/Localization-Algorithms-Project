# Comparative Study of Localization Algorithms

This project presents a comparative analysis of four prominent localization algorithms used in autonomous driving and robotics:

- Extended Kalman Filter (EKF)
- Unscented Kalman Filter (UKF)
- Particle Filter (PF)
- Factor Graph-based SLAM (using GTSAM)

The objective is to evaluate their performance on real-world data from the KITTI dataset, which includes sensor measurements such as GPS, IMU, and LiDAR.

### File Descriptions

**data.py:**  
Loads and preprocesses the KITTI dataset into a pandas DataFrame, combining pose, IMU, and GPS data, and saves the cleaned dataset to a CSV file.  
**helper.py:**  
Includes functions to extract pose from OXTS packets, compute time deltas, velocity, yaw rate, and pseudo LiDAR odometry.

### Dependencies

- numpy
- pandas
- pykitti
