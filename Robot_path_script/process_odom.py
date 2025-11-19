import math
import numpy as np
from open_file import get_timestamp, get_by_path

def get_yaw(orientation_data, config):
    """Calculate yaw from orientation using config paths."""
    x = get_by_path(orientation_data, config["orientation_field"]["x"])
    y = get_by_path(orientation_data, config["orientation_field"]["y"])
    z = get_by_path(orientation_data, config["orientation_field"]["z"])
    w = get_by_path(orientation_data, config["orientation_field"]["w"])
    
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)

def process_odom(odom_data, config):
    sorted_odoms = sorted(odom_data, key=lambda x: get_timestamp(x, config)) if odom_data else []
    return sorted_odoms

def get_orientation_dict(odom_msg, config):
    """Extract orientation as a dictionary with x, y, z, w keys."""
    return {
        'x': get_by_path(odom_msg, config["orientation_field"]["x"]),
        'y': get_by_path(odom_msg, config["orientation_field"]["y"]),
        'z': get_by_path(odom_msg, config["orientation_field"]["z"]),
        'w': get_by_path(odom_msg, config["orientation_field"]["w"])
    }

def odom_data(sorted_odoms, config):
    has_odoms = len(sorted_odoms) > 0
    if has_odoms:
        odom_times = np.array([get_timestamp(o, config) for o in sorted_odoms])
        odom_x = np.array([get_by_path(o, config["position_field"]["x"]) for o in sorted_odoms])
        odom_y = np.array([get_by_path(o, config["position_field"]["y"]) for o in sorted_odoms])
        odom_yaw = np.array([get_yaw(o, config) for o in sorted_odoms])
        odom_orientation = np.array([get_orientation_dict(o, config) for o in sorted_odoms])
        return odom_times, odom_x, odom_y, odom_yaw, odom_orientation
    else:
        return None, None, None, None, None
    
def adjust_odom_data(odom_data, shift_position):
    adjusted_odom_data = []
    diff = odom_data[0] + shift_position 
    # diff = 0

    for idx, odom in enumerate(odom_data):
        if idx != 0:
            odom + diff
        adjusted_odom_data.append(odom)
    print(f'\n=====\nodom data: {odom_data[0]}\tshift position: {shift_position}\tdiff: {diff}\nodom data: {odom_data[:5]}\nadjusted: {adjusted_odom_data[:5]}\n=====\n')
    return adjusted_odom_data
    # return [odom + diff for odom in odom_data]