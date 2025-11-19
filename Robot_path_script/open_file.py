import os
import json
import yaml
import re
from handle_cas_data import get_cas_coord

def get_by_path(data, path):
    """Access nested dict keys using dot notation."""
    keys = path.split('.')
    for key in keys:
        data = data[key]
    return data

def flatten_directory(dir_path):
    flatten_file_list = []

    # dir_list = os.listdir(dir_path)
    for _par_dir, _dir_list, _file_list in os.walk(dir_path):
        # print(f'root: {root}\ndirs: {dirs}\nfiles: {files}')

        if len(_file_list):
            for _file in _file_list:
                f_path = os.path.join(_par_dir, _file)
                flatten_file_list.append(f_path)

    # print(len(flatten_file_list))
    return flatten_file_list

def detect_ros_version(data):
    """Detect ROS version from the data structure."""
    # Handle empty data
    if not data or (isinstance(data, list) and len(data) == 0):
        print("Warning: Empty data provided for ROS version detection. Using ROS1 as fallback.")
        return 'ros1'
    
    if isinstance(data, list) and len(data) > 0:
        sample = data[0]
        # Handle nested lists - keep going deeper until we find a dict
        while isinstance(sample, list) and len(sample) > 0:
            sample = sample[0]
    else:
        sample = data
    
    # Handle case where we still have empty data after unwrapping
    if not sample or (isinstance(sample, list) and len(sample) == 0):
        print("Warning: No valid data found after unwrapping for ROS version detection. Using ROS1 as fallback.")
        return 'ros1'
    
    # Check timestamp structure to determine ROS version
    try:
        stamp = sample['header']['stamp']
        # Check for ROS2 first (more specific)
        if 'sec' in stamp and 'nanosec' in stamp:
            return 'ros2'
        elif 'secs' in stamp and 'nsecs' in stamp:
            return 'ros1'
    except (KeyError, TypeError) as e:
        print(f"Warning: Could not detect ROS version from data structure. Error: {e}")
        print(f"Sample data: {sample}")
        pass
    
    # Default fallback
    print("Warning: Using ROS1 as fallback")
    return 'ros1'

def flatten_data(data):
    """Flatten nested lists into a single flat list."""
    if not isinstance(data, list):
        return [data]
    
    flattened = []
    for item in data:
        if isinstance(item, list):
            # Recursively flatten nested lists
            flattened.extend(flatten_data(item))
        else:
            flattened.append(item)
    return flattened

def load_config():
    """Load configuration from YAML file."""
    config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def input_file(root_filepath, robot_name, path_num, scene_list=None):
    # If scene_list is not provided, load both virtual and actual
    if scene_list is None:
        scene_list = ['virtual', 'actual']
    
    # Normalize scene_list to lowercase for comparison
    scene_list = [s.lower() for s in scene_list]
    load_virtual = 'virtual' in scene_list
    load_actual = 'actual' in scene_list

    all_folders = flatten_directory(root_filepath)
    bot_folders = [folder for folder in all_folders if robot_name in folder.split('/')]

    actual_list, virtual_list = [], []
    virtual_odom_list, actual_odom_list = [], []
    virtual_scan_list, actual_scan_list = [], []

    for folder in bot_folders:
        folder_name = folder.split('/')[-2]
        if robot_name == "maxbot" and not folder_name.startswith("run"):
            folder_name = folder_name + "_" + folder.split('/')[-3]
        match = re.search(r'(\d+)[^\d]+(\d+)', folder_name)

        # separate actual and virtual folders
        if match and match.group(2) == path_num:
            if folder.split('/')[-3] == 'virtual' and load_virtual:
                virtual_list.append(folder)
            elif folder.split('/')[-3] == 'actual' and load_actual:
                actual_list.append(folder)


        # separate odom and scan files
        if load_virtual and folder.split('/')[-1].split('_')[0] == 'odom' and 'virtual' in folder.split('/') and match.group(2) == path_num:
            virtual_odom_list.append(folder)
        if load_virtual and folder.split('/')[-1].split('_')[0] == 'scan' and 'virtual' in folder.split('/') and match.group(2) == path_num:
            virtual_scan_list.append(folder)

        if load_actual and folder.split('/')[-1].split('_')[0] == 'scan' and 'actual' in folder.split('/') and match.group(2) == path_num:
            actual_scan_list.append(folder)
        elif load_actual and folder.split('/')[-1].split('_')[0] == 'odom' and 'actual' in folder.split('/') and match.group(2) == path_num:
            actual_odom_list.append(folder)

    folder_path_names = [folder.split('/')[-2] for folder in virtual_odom_list]

    # virtual
    print(f"\n=== Loading Virtual Odometry Files ===")
    processed_virtual_odom_list = []
    for i in range(len(virtual_odom_list)):
        try:
            with open(virtual_odom_list[i], 'r', encoding='utf-8') as f:
                odom_data = json.load(f)
                flattened_data = flatten_data(odom_data)
                # Filter out non-dict items that might be strings
                valid_data = [item for item in flattened_data if isinstance(item, dict)]
                
                if valid_data:
                    processed_virtual_odom_list.append(valid_data)
                    print(f"Loaded {len(valid_data)} valid odometry messages from {virtual_odom_list[i]}")
                else:
                    print(f"Warning: No valid odometry messages found in {virtual_odom_list[i]}")
                    
        except json.JSONDecodeError as e:
            print(f"  ✗ ERROR: JSON decode failed in file: {virtual_odom_list[i]}")
            print(f"     Line {e.lineno}, Column {e.colno}")
            print(f"     Error: {e.msg}")
            print(f"     Position in file: char {e.pos}")
            print(f"  -> SKIPPING this file")
            continue
        except Exception as e:
            print(f"  ✗ ERROR: Failed to load {virtual_odom_list[i]}")
            print(f"     Error: {e}")
            print(f"  -> SKIPPING this file")
            continue

    print(f"\n=== Loading Actual Odometry Files ===")
    processed_actual_odom_list = []
    for i in range(len(actual_odom_list)):
        try:
            with open(actual_odom_list[i], 'r', encoding='utf-8') as f:
                odom_data = json.load(f)
                flattened_data = flatten_data(odom_data)
                # Filter out non-dict items that might be strings
                valid_data = [item for item in flattened_data if isinstance(item, dict)]
                
                if valid_data:
                    processed_actual_odom_list.append(valid_data)
                    print(f"Loaded {len(valid_data)} valid odometry messages from {actual_odom_list[i]}")
                else:
                    print(f"Warning: No valid odometry messages found in {actual_odom_list[i]}")
                    
        except json.JSONDecodeError as e:
            print(f"  ✗ ERROR: JSON decode failed in file: {file_path}")
            print(f"     Line {e.lineno}, Column {e.colno}")
            print(f"     Error: {e.msg}")
            print(f"     Position in file: char {e.pos}")
            print(f"  -> SKIPPING this file")
            continue
        except Exception as e:
            print(f"  ✗ ERROR: Failed to load {file_path}")
            print(f"     Error: {e}")
            print(f"  -> SKIPPING this file")
            continue

    print(f"\n=== Summary ===")
    print(f"Virtual files loaded: {len(processed_virtual_odom_list)}/{len(virtual_odom_list)}")
    print(f"Actual files loaded: {len(processed_actual_odom_list)}/{len(actual_odom_list)}")
    
    # Auto-detect ROS version and load appropriate config
    virtual_ros_version = detect_ros_version(processed_virtual_odom_list[0]) if processed_virtual_odom_list else None
    virtual_config = load_config()[virtual_ros_version] if virtual_ros_version else None

    actual_ros_version = detect_ros_version(processed_actual_odom_list[0]) if processed_actual_odom_list else None
    actual_config = load_config()[actual_ros_version] if actual_ros_version else None

    return processed_virtual_odom_list, processed_actual_odom_list, virtual_config, actual_config, folder_path_names

def get_timestamp(msg, config):
    """Get timestamp from message using config."""
    sec = get_by_path(msg, config["time_field"]["sec"])
    nsec = get_by_path(msg, config["time_field"]["nsec"])
    return sec + nsec * 1e-9

def input_cas_data(filepath):
    filename = os.path.basename(filepath)
    result = get_cas_coord(filename)
    print(result)
