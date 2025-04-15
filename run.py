from data import load_data, preprocess_data

from algorithms import run_ekf, run_pf, run_factor_graph
from visualizer import plot_trajectories, plot_bar_graph
from evaluator import compute_haversine_rmse
from helper import init_results, init_plots
from algorithms import run_ekf, run_pf, run_factor_graph

PLOTS_DIR = "plots/"

DATA_FILES = {
    "city": ["2011_09_26", "0005"],
    "residential": ["2011_09_26", "0039"],
    "road": ["2011_09_26", "0028"],
    "campus": ["2011_09_28", "0039"],
    "person": ["2011_09_28", "0094"],
}  # Format is {scenario: [date, drive]}

datasets = load_data(DATA_FILES)
processed_data = preprocess_data(datasets, save=True)

estimates, rmses, runtimes = init_results(DATA_FILES)
trajectories_plot, rmses_plot, runtimes_plot = init_plots(PLOTS_DIR)


# Iterate through each scenario and run the algorithms
for scenario, df in processed_data.items():
    print(f"\nScenario: {scenario}")

    print("EKF")
    ekf_estimates, ekf_time = run_ekf(df)
    ekf_rmse = compute_haversine_rmse(df, ekf_estimates, algorithm="ekf")
    estimates[scenario].append(ekf_estimates)
    rmses[scenario].append(ekf_rmse)
    runtimes[scenario].append(ekf_time)

    print("\nPF")
    pf_estimates, pf_time = run_pf(df)
    pf_rmse = compute_haversine_rmse(df, pf_estimates, algorithm="pf")
    estimates[scenario].append(pf_estimates)
    rmses[scenario].append(pf_rmse)
    runtimes[scenario].append(pf_time)
    
    # Factor Graph
    print("\nFactor Graph SLAM")
    fg_estimates, fg_time = run_factor_graph(df)
    fg_rmse = compute_haversine_rmse(df, fg_estimates, algorithm="fg")
    estimates[scenario].append(fg_estimates)
    rmses[scenario].append(fg_rmse)
    runtimes[scenario].append(fg_time)

# Plot trajectories for each scenario
for scenario, algo_estimates in estimates.items():
    ekf_estimates, pf_estimates, fg_estimates = algo_estimates
    df = processed_data[scenario]
    fig = plot_trajectories(df, ekf_estimates, pf_estimates, fg_estimates, scenario)
    with open(trajectories_plot, "a") as f:
        f.write(fig.to_html(full_html=False, include_plotlyjs="cdn"))

# Plot RMSE bar graph
fig = plot_bar_graph(rmses, "RMSE")
with open(rmses_plot, "a") as f:
    f.write(fig.to_html(full_html=False, include_plotlyjs="cdn"))

# Plot runtimes bar graph
fig = plot_bar_graph(runtimes, "Runtimes")
with open(runtimes_plot, "a") as f:
    f.write(fig.to_html(full_html=False, include_plotlyjs="cdn"))
