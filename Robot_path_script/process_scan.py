import numpy as np
from open_file import get_timestamp

def process_scan(scan_data, config):
    sorted_scans = sorted(scan_data, key=lambda x: get_timestamp(x, config)) if scan_data else []
    return sorted_scans

def get_time_diffs(sorted_odom, config):
    timestamps = [get_timestamp(odom, config) for odom in sorted_odom]
    time_diffs = [(timestamps[i+1] - timestamps[i]) * 1000 for i in range(len(timestamps)-1)]
    median_diff = np.median(time_diffs) if time_diffs else 500
    return time_diffs, median_diff

