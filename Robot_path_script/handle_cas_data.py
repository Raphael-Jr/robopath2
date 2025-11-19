import os, json, yaml, re
from datetime import datetime, timedelta
import numpy as np

data_path = ""

def rotate_coordinates(x, y, angle_degrees):
    """Rotate x, y coordinates by angle_degrees around origin (0,0)"""
    angle_rad = np.radians(angle_degrees)
    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)
    
    rotated_x = x * cos_angle - y * sin_angle
    rotated_y = x * sin_angle + y * cos_angle
    
    return rotated_x, rotated_y

def adjust_odom_data(odom_data, shift_position):
    """Adjust odom data by shifting position"""
    adjusted_odom_data = []
    diff = odom_data[0] + shift_position 

    for idx, odom in enumerate(odom_data):
        if idx != 0:
            odom + diff
        adjusted_odom_data.append(odom)
    return adjusted_odom_data

class DataIO:
    def __init__(self, data_path):
        self.data_path = data_path

    def _parse_time(self, line):
        """Extracts HH:MM:SS from log line and returns datetime.time"""

        try:
            time_str = line.split("at")[1].split("|")[0].strip()  # e.g. "07:15:59"
            return time_str
        except:
            return ''

    def get_log(self, f_path):
        ''' Parse log info '''
        re_pattern = r'/\w+: ({.*})'
        data_list = []

        with open(f_path, 'r') as fr:
            # get log line if time exists
            for line in fr:
                log_time = self._parse_time(line)
                if not log_time:
                    continue
                match = re.search(re_pattern, line)
                if match:
                    data = json.loads(match.group(1))
                    data['log_time'] = log_time
                    data_list.append(data)
                   
        return data_list

    def get_yaml(self, f_path):
        """Load configuration from YAML file."""
        with open(f_path, 'r') as fr:
            return yaml.safe_load(fr)

    def get_data(self, robot_name, scene, log_name):
        ''' Get ROS Log Data '''
        folder_path = os.path.join(self.data_path, robot_name, scene)

        # get file from folder by name + get data
        f_name = [f for f in os.listdir(folder_path) if log_name in f][0]
        f_path = os.path.join(folder_path, f_name)
        data_list = self.get_log(f_path)

        return data_list
        

class ROSETL_CAS:
    def __init__(self, data_list):
        self.data_list = data_list

    def _backfill_time(self, _time, duration, _format="%H:%M:%S"):
        ''' Backfill end time if missing '''
        new_time = datetime.strptime(_time, _format) + timedelta(seconds=duration)
        return new_time.strftime(_format)
    
    def _convert_time(self, _time, _format="%H:%M:%S", hr_offset=-8):
        #################### added -20 minutes to sync with cas coord ####################
        new_dt = datetime.strptime(_time, _format) + timedelta(hours=hr_offset)
        new_time = new_dt.strftime(_format)
        # print(f'convert time: {_time} - {new_time}')
        return new_time

    def _format_interval(self, data_dict):
        ''' Convert to format interval '''
        interval_dict = {}

        for dp in data_dict:
            dp_log = data_dict[dp]
            interval_dict[dp] = (dp_log['start_time'], dp_log['end_time'])
        
        return interval_dict

    def transform(self):
        new_data_dict = {}

        for dp in self.data_list:
            dp_log = self.data_list[dp]
            new_dp_log = dp_log
            dp_start_time, dp_end_time = dp_log['start_time'], dp_log['end_time']

            # backfill end time
            if dp_end_time == '':
                dp_end_time = self._backfill_time(dp_start_time, dp_log['duration'])
                # print(dp_end_time)

            # convert time
            new_dp_start_time, new_dp_end_time = self._convert_time(dp_start_time), self._convert_time(dp_end_time)
            new_dp_log['start_time'], new_dp_log['end_time'] = new_dp_start_time, new_dp_end_time
            new_data_dict[dp] = new_dp_log

        # format 
        interval_dict = self._format_interval(new_data_dict)
        return interval_dict    

class ROSEDA_CAS:
    def __init__(self, data_list, log_dict):
        self.data_list = data_list
        self.log_dict = log_dict

    def _to_time(self, _time,  _format="%H:%M:%S"):
        return datetime.strptime(_time, _format).time()

    def _get_cas_coord(self, dp_dict, topic_name='global_pose'):
        if topic_name in dp_dict.keys():
            return dp_dict[topic_name]

    def process_cas_coords(self):
        ''' get coordinates from log file '''
        coord_dict = {}

        for path_name, (start, end) in self.log_dict.items():
            start_time, end_time = self._to_time(start), self._to_time(end)

            log_list = [dp for dp in self.data_list if start_time <= self._to_time(dp['log_time']) <= end_time]
            coord_list = [self._get_cas_coord(log) for log in log_list if self._get_cas_coord(log)]

            coord_dict[path_name] = coord_list

            
        return coord_dict

def get_log_filenames(yaml_path, path_num):
    """Extract the log file name and path label (e.g., P1) from the yaml file, only for matching path_num"""
    # Initialize DataIO with empty string since we only need get_yaml which doesn't use data_path
    dataio = DataIO(data_path="")
    yaml_file = dataio.get_yaml(yaml_path)
    filenames = []
    path_labels = []
    for key, entry in yaml_file.items():
        f_name = entry.get('file_name')
        if f_name:
            match = re.search(r'(P\d+)', key)
            if match and match.group(1) == f'P{path_num}':
                filenames.append(f_name)
                path_labels.append(key)
    return filenames, path_labels

def get_cas_coord(filename):

    # define robot name
    robot_name, scene = 'cas', 'actual'

    # file name
    log_file_name = 'timelog_cas_new.yaml'
    data_file_name = filename

    # Initialize DataIO with the data path from main.py config
    # This path is set by main.py: DataIO(config['cas_data_path'])
    dataio_yaml = DataIO(data_path)
    log_dict = dataio_yaml.get_yaml(os.path.join(dataio_yaml.data_path, log_file_name))
    transformed_log_dict = ROSETL_CAS(log_dict).transform()

    # transformed_log_dict = {"test path 1": ("03:45:20", "03:45:44")} # testing

    # get ros log data - use the main data path where actual log files are stored
    dataio_data = DataIO(data_path="/opt/nas_data/Robot_paths/data")
    data_list = dataio_data.get_data(robot_name, scene, data_file_name)

    # get cas coordinates
    coordinate_dict = ROSEDA_CAS(data_list, transformed_log_dict).process_cas_coords()

    return coordinate_dict

def get_xy_cas(filenames, rotation_angle):
    rotated_x_max, rotated_y_max = 0, 0
    all_x = []
    all_y = []
    for filename in filenames:
        cas_data = get_cas_coord(filename)
        if cas_data is None:
            print("No CAS data found")
            return None, None
        
        # Each filename represents one run, and we only want the first path from each file
        for key, coord_list in cas_data.items():
            if len(coord_list) == 0:
                continue
            print(f"Key: {key}")
            current_x = []
            current_y = []
            for point in coord_list:
                current_x.append(point["x"])
                current_y.append(point["y"])
            start_coords = (current_x[0], current_y[0])
            # Convert lists to numpy arrays before rotation
            current_x = np.array(current_x)
            current_y = np.array(current_y)
            current_x, current_y = rotate_coordinates(current_x, current_y, rotation_angle)
            rotated_x, rotated_y = adjust_odom_data(current_x, start_coords[0]), adjust_odom_data(current_y, start_coords[1])
            
            # Append each run as a separate array (flatten the nested structure)
            all_x.append(rotated_x)
            all_y.append(rotated_y)

            rotated_x_max = max(rotated_x) if max(rotated_x) > rotated_x_max else rotated_x_max
            rotated_y_max = max(rotated_y) if max(rotated_y) > rotated_y_max else rotated_y_max
            
            # Only take the first path from each file
            break

    if len(all_x) > 0:
        return all_x, all_y
    else:
        return None, 