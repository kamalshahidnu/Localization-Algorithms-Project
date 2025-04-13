import plotly.graph_objects as go
import pandas as pd
from ast import Dict

COLOR_MAP = {"ekf": "red", "pf": "green", "gps": "blue"}


def plot_trajectories(gps_df, ekf_estimates, pf_estimates, scenario):
    """
    Plots the GPS trajectory from KITTI vs estimated trajectories.

    Parameters:
    - gps_df: pandas DataFrame with columns 'lat', 'lon' (GPS ground truth)
    - ekf_estimates: pandas DataFrame with columns containing EKF estimates of 'lat', 'lon'
    - pf_estimates: pandas DataFrame with columns containing PF estimates of 'lat', 'lon'
    """
    fig = go.Figure()

    # Add GPS trajectory
    fig.add_trace(
        go.Scatter(
            x=gps_df["lon"],
            y=gps_df["lat"],
            mode="lines",
            name="GPS (Ground Truth)",
            line=dict(color=COLOR_MAP["gps"], dash="dash"),
        )
    )

    # Add EKF and PF trajectories
    add_line(fig, ekf_estimates, "ekf")
    add_line(fig, pf_estimates, "pf")

    # Update layout
    fig.update_layout(
        title=f"Estimated Trajectory vs GPS (Lat/Lon) - {scenario}",
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        legend=dict(title="Legend"),
        showlegend=True,
    )

    fig.update_yaxes(scaleanchor="x", scaleratio=1)  # Ensure equal axis scaling

    return fig


def add_line(fig, estimates: pd.DataFrame, algorithm: str):
    """
    Adds a trajectory plot for a specific algorithm to the figure.

    Parameters:
    - fig: Plotly figure object
    - estimates: pandas DataFrame with columns containing estimates of 'lat', 'lon'
    - algorithm: Algorithm name (e.g., 'ekf', 'pf')
    """
    lon_col = f"{algorithm}_lon"
    lat_col = f"{algorithm}_lat"
    label = f"{algorithm.upper()} Estimated"

    fig.add_trace(
        go.Scatter(
            x=estimates[lon_col],
            y=estimates[lat_col],
            mode="lines",
            name=label,
            line=dict(color=COLOR_MAP[algorithm]),
        )
    )


def plot_bar_graph(metric_values: Dict, metric: str):
    """
    Plots side-by-side bar graphs for RMSE values or runtimes of multiple algorithms for each scenario.

    Args:
        metric_values (Dict): Dictionary with scenarios as keys and dictionaries of algorithm values as values.
        metric (str): The metric being compared (e.g., "RMSE", "Runtime").
    """
    fig = go.Figure()
    scenarios = list(metric_values.keys())

    for i, (algo, color) in enumerate(COLOR_MAP.items()):
        if algo == "gps":
            continue
        fig.add_trace(
            go.Bar(
                name=algo.upper(),
                x=scenarios,
                y=[v[i] for v in metric_values.values()],
                marker_color=color,
            )
        )

    fig.update_layout(
        title=f"{metric} Comparison",
        xaxis=dict(title="Scenarios"),
        yaxis_title=f"{metric}",
        barmode="group",
        legend=dict(title="Algorithms"),
        yaxis=dict(range=[0, None]),  # Start y-axis from 0
    )

    return fig
