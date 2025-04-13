from ast import Dict
import numpy as np
import pykitti
import pandas as pd
import os
import requests
from tqdm import tqdm
import zipfile
from helper import (
    extract_pose_from_oxts,
    verify_data_types,
    compute_velocity_yawrate,
    compute_lidar_odometry,
)

BASE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/"
RAW_DATA_FOLDER = f"./raw_data/"
PROCESSED_DATA_FOLDER = f"./processed_data/"
DATA_FILES = {"city": ["2011_09_26", "0001"]}  # Format is {scenario: [date, drive]}


def fetch_data(
    base_url: str = BASE_URL,
    dest_folder: str = RAW_DATA_FOLDER,
    data_files: Dict = DATA_FILES,
) -> None:
    """
    Download the KITTI dataset files from the specified base URL to the destination folder.
    """

    for scenario, (date, drive_no) in data_files.items():
        filepath = dest_folder + date
        # Check if the file already exists
        if os.path.exists(filepath):
            print(f"\n{scenario} files already exist. Skipping download.")
            continue

        # Check if the destination folder exists, if not, create it
        if not os.path.exists(dest_folder):
            os.makedirs(dest_folder)

        print(f"\nDownloading {scenario} data")
        files_to_download = [
            f"{date}_drive_{drive_no}/{date}_drive_{drive_no}_sync.zip",
            f"{date}_calib.zip",
        ]

        for file in files_to_download:
            url = base_url + file
            download_data(url, dest_folder)


def download_data(url: str, dest_folder: str) -> None:
    """
    Download files from the KITTI website to the specified destination folder.
    If the file already exists, it will skip the download.
    If the file is a zip file, it will extract its contents to the destination folder.
    """

    filename = url.split("/")[-1]
    filepath = os.path.join(dest_folder, filename)

    # Download the file
    print(f"...Downloading {filename}")
    response = requests.get(url, stream=True)

    if response.status_code != 200:
        print(f"Failed to download {url} - Status Code: {response.status_code}")
        return None

    total = int(response.headers.get("content-length", 0))

    with open(filepath, "wb") as file, tqdm(
        desc=filename, total=total, unit="B", unit_scale=True, unit_divisor=1024
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            bar.update(size)

    print(f"...Downloaded {filename}")

    # If the file is a zip file, extract it
    if filepath.endswith(".zip"):
        print(f"...Extracting {filepath}...")
        with zipfile.ZipFile(filepath, "r") as zip_ref:
            zip_ref.extractall(dest_folder)
        print(f"...Extracted to {dest_folder}")

    # Delete the zip file after extraction
    if os.path.exists(filepath):
        os.remove(filepath)
        print(f"...Deleted zip file {filename}")


def load_data(
    data_files: Dict = DATA_FILES,
) -> Dict:
    """Load the raw data from pykitti dataset."""
    fetch_data(data_files=data_files)
    datasets = {}  # Format = {scenario: dataset}
    for scenario, (date, drive_no) in data_files.items():
        datasets[scenario] = pykitti.raw(RAW_DATA_FOLDER, date, drive_no)
    return datasets


def preprocess_data(
    datasets: Dict, save: bool = False, dest_folder: str = PROCESSED_DATA_FOLDER
) -> Dict:
    """Preprocess the OXTS data and make a DataFrame."""

    preprocessed_data = {}  # Format = {scenario: DataFrame}
    for scenario, dataset in datasets.items():
        csv_name = f"processed_data_{scenario}.csv"
        csv_filepath = dest_folder + csv_name

        # Check if the file already exists
        if os.path.exists(csv_filepath):
            print(f"\nFile {csv_name} already exists. Skipping processing.")
            preprocessed_data[scenario] = pd.read_csv(csv_filepath)
            continue

        print(f"\nPreprocessing {scenario} data")
        df = preprocess(dataset)
        preprocessed_data[scenario] = df

        if save:
            # Check if the destination folder exists, if not, create it
            if not os.path.exists(dest_folder):
                os.makedirs(dest_folder)

            df.to_csv(dest_folder + csv_name, index=False)

    return preprocessed_data


def preprocess(dataset: pykitti.raw) -> pd.DataFrame:
    """Preprocess the OXTS data and make a DataFrame."""
    # Extract sensor data
    oxts = dataset.oxts  # Contains IMU and GPS data
    timestamps = dataset.timestamps

    # Extract the pose, IMU and GPS data
    poses = np.array([extract_pose_from_oxts(o.T_w_imu) for o in oxts])
    imu_data = np.array([[o.packet.ax, o.packet.ay, o.packet.wz] for o in oxts])
    gps_data = np.array([[o.packet.lat, o.packet.lon, o.packet.alt] for o in oxts])

    # Create a DataFrame
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "x": poses[:, 0],
            "y": poses[:, 1],
            "yaw": poses[:, 2],
            "accel_x": imu_data[:, 0],
            "accel_y": imu_data[:, 1],
            "gyro_z": imu_data[:, 2],
            "lat": gps_data[:, 0],
            "lon": gps_data[:, 1],
            "alt": gps_data[:, 2],
        }
    )

    df = verify_data_types(df)
    df = df.sort_values(by="timestamp").reset_index(drop=True)

    df = compute_velocity_yawrate(df)
    df = compute_lidar_odometry(df)

    return df


if __name__ == "__main__":
    datasets = load_data()
    processed_data = preprocess_data(datasets, save=True)
