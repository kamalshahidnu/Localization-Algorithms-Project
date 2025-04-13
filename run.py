import pandas as pd
from data import load_data, preprocess
import matplotlib.pyplot as plt

from algorithms import run_ekf, run_pf
from visualizer import plot_trajectories
from evaluator import compute_haversine_rmse


df = pd.read_csv("kitti_cleaned_data_2011_09_26_0005.csv")
ekf_estimates = run_ekf(df)
rmse = compute_haversine_rmse(df, ekf_estimates, algorithm="ekf")
plot_trajectories(df, ekf_estimates, algorithm="ekf")

pf_estimates = run_pf(df)
rmse = compute_haversine_rmse(df, pf_estimates, algorithm="pf")
plot_trajectories(df, pf_estimates, algorithm="pf")

plt.show()
