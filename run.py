import pandas as pd
from data import load_data, preprocess

from algorithms_ekf import run_ekf
from visualizer import plot_trajectories
from evaluator import compute_haversine_rmse

from algorithms_pf import run_pf
from visualizer import plot_trajectories_pf
from evaluator import compute_haversine_rmse_pf


df = pd.read_csv("kitti_cleaned_data_2011_09_26_0005.csv")
ekf_estimates = run_ekf(df)
rmse = compute_haversine_rmse(df, ekf_estimates)
print(f"RMSE: {rmse:.2f} meters")
plot_trajectories(df, ekf_estimates)

pf_estimates = run_pf(df)
rmse = compute_haversine_rmse_pf(df, pf_estimates)
print(f"RMSE: {rmse:.2f} meters")
plot_trajectories_pf(df, pf_estimates)
