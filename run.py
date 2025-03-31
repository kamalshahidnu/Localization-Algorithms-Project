import pandas as pd
from data import load_data, preprocess
from algorithms import run_ekf
from visualizer import plot_trajectories
from evaluator import compute_haversine_rmse

# dataset = load_data()
# df = preprocess(dataset)

df = pd.read_csv("kitti_cleaned_data.csv")
ekf_estimates = run_ekf(df)
rmse = compute_haversine_rmse(df, ekf_estimates)
print(f"RMSE: {rmse:.2f} meters")
plot_trajectories(df, ekf_estimates)
