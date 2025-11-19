from open_file import input_file
from process_odom import process_odom
from animate import plot_trajectory, plot_trajectory_cas_actual
from handle_cas_data import DataIO
import os
from datetime import datetime

def main(config):
    output_dir = os.path.join(os.path.join(os.path.dirname(__file__)), config['output_dir'])
    os.makedirs(output_dir, exist_ok=True)

    for robot_name in config['robot']:
        for path_num in config['path_num']:
            virtual_odom_data, actual_odom_data, virtual_config, actual_config, folder_path_names = input_file(config["root_filepath"], robot_name, path_num, config['scene'])

            path_name = f"{robot_name}_{config['scene'][0]}_{path_num}" if len(config['scene']) == 1 else f"{robot_name}_virtual-vs-actual_path{path_num}"

            virtual_sorted_odoms = [process_odom(odom_log, virtual_config) for odom_log in virtual_odom_data]
            actual_sorted_odoms = [process_odom(odom_log, actual_config) for odom_log in actual_odom_data]

            plot_trajectory(virtual_sorted_odoms, actual_sorted_odoms, virtual_config, actual_config, f"{output_dir}/{robot_name}", path_name, folder_path_names, robot_name, path_num, config['background_image_path'], config['scene'])

def main_cas(config):
    output_dir = os.path.join(os.path.join(os.path.dirname(__file__)), config['output_dir'])
    os.makedirs(output_dir, exist_ok=True)

    for robot_name in config['robot']:
        for path_num in config['path_num']:
            plot_trajectory_cas_actual(path_num, output_dir)


if __name__ == '__main__':

    config = {
        "root_filepath": "/opt/nas_data/Robot_paths/data",
        "output_dir": "",
        # "background_image_path": "/opt/nas_data/Robot_paths/data/bg-cropped.png",
        "background_image_path": "",
        "robot": ["cas"], # matching the nas folder name ["maxbot", "ldc", "cas"]
        # "robot": ["maxbot", "ldc", "cas"], # matching the nas folder name ["maxbot", "ldc", "cas"]
        "scene": ["actual"],  # options: "actual", "virtual"
        "path_num": ["1", "2", "3", "4", "5"],
        "cas_data_path": "/opt/nas_data/Robot_paths/data/"
    }

    dataIO = DataIO(config['cas_data_path'])
    config['output_dir'] = f"outputs_2/{config['scene'][0]}" if len(config['scene']) == 1 else f"outputs/virtual-vs-actual"
    
    main(config)
