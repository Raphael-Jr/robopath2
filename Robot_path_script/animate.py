import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.colors as mcolors
import numpy as np
from scipy.interpolate import interp1d
from process_odom import odom_data, adjust_odom_data
from handle_cas_data import get_cas_coord, get_xy_cas, get_log_filenames
from detect_star_centers import detect_star_centers, map_trajectory_to_stars
from handle_csv import get_csv_data, make_csv
import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import pandas as pd
import csv
from PIL import Image

def rotate_coordinates(x, y, angle_degrees):
    """
    Rotate x, y coordinates by angle_degrees around origin (0,0)
    
    Args:
        x, y: arrays of coordinates
        angle_degrees: rotation angle in degrees (positive = counterclockwise)
    
    Returns:
        rotated_x, rotated_y: rotated coordinates
    """
    angle_rad = np.radians(angle_degrees)
    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)
    
    rotated_x = x * cos_angle - y * sin_angle
    rotated_y = x * sin_angle + y * cos_angle
    
    return rotated_x, rotated_y

def pad_to_length(array, target_length):
    """Pad array to target_length by repeating the last value."""
    if len(array) >= target_length:
        return array
    
    # Get the last value
    last_value = array[-1]
    
    # Calculate how many copies we need
    padding_needed = target_length - len(array)
    
    # Create padding array
    if isinstance(array, np.ndarray):
        if array.ndim == 1:
            # 1D array (timestamps, x, y, yaw)
            padding = np.full(padding_needed, last_value)
        else:
            # 2D array (coordinates, orientation dicts)
            padding = np.array([last_value] * padding_needed)
        return np.concatenate([array, padding])
    else:
        # List
        return list(array) + [last_value] * padding_needed

def resample_path(path, num_samples):
    path = np.array(path)
    diffs = np.diff(path, axis=0)
    distances = np.linalg.norm(diffs, axis=1)
    cumulative_sum = np.concatenate(([0], np.cumsum(distances)))
    sum_normalized = cumulative_sum / cumulative_sum[-1]

    interpolate_x = interp1d(sum_normalized, path[:, 0])
    interpolate_y = interp1d(sum_normalized, path[:, 1])

    path_progress = np.linspace(0, 1, num_samples)
    new_x = interpolate_x(path_progress)
    new_y = interpolate_y(path_progress)

    return np.vstack((new_x, new_y)).T

def transform_path(path, a_start, a_end, v_start, v_end):
    path = np.array(path)
    a_vector = a_end - a_start
    v_vector = v_end - v_start

    scale = np.linalg.norm(v_vector) / np.linalg.norm(a_vector)

    theta = np.arctan2(v_vector[1], v_vector[0]) - np.arctan2(a_vector[1], a_vector[0])
    R = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)]
    ])

    path_transformed = (path - a_start) * scale
    path_transformed = path_transformed @ R.T
    path_transformed += v_start

    return path_transformed

def plot_trajectory(virtual_sorted_odoms, actual_sorted_odoms, virtual_config, actual_config, save_path, path_name, folder_path_names, robot_name, path_num, background_image_path, scene_list=None):

    virtual_odom_times_arr = []
    virtual_odom_x = []
    virtual_odom_y = []
    virtual_odom_yaw = []
    virtual_odom_orientation = []

    actual_odom_times_arr = []
    actual_odom_x = []
    actual_odom_y = []
    actual_odom_yaw = []
    actual_odom_orientation = []

    all_virtual_paths = []
    all_virtual_yaws = []
    all_virtual_times = []
    all_virtual_orientations = []

    all_actual_paths = []
    all_actual_yaws = []
    all_actual_times = []
    all_actual_orientations = []

    colors = list(mcolors.BASE_COLORS) + list(mcolors.CSS4_COLORS)
    
    # Define separate line styles for virtual and actual
    virtual_linestyle = ':'  # dotted line for virtual
    actual_linestyle = '-'   # solid line for actual

    # ROTATION SETTINGS
    rotation_angle = 180  # Degrees to rotate the trajectory data (change this value)
    # 0 for path 2, 180 for the others

    # Process virtual data if available
    if virtual_sorted_odoms:
        for path_idx, odom in enumerate(virtual_sorted_odoms):
            odom_times, odom_x_data, odom_y_data, odom_yaw_data, odom_orientation = odom_data(odom, virtual_config)
            # Apply rotation to the trajectory data
            rotated_x, rotated_y = rotate_coordinates(odom_x_data, odom_y_data, rotation_angle)
            all_virtual_paths.append(np.column_stack((rotated_x, rotated_y)))
            all_virtual_yaws.append(odom_yaw_data + np.radians(rotation_angle))
            all_virtual_orientations.append(odom_orientation)
            all_virtual_times.append(odom_times)

    # Process actual data if available
    if actual_sorted_odoms:
        for path_idx, odom in enumerate(actual_sorted_odoms):
            odom_times, odom_x_data, odom_y_data, odom_yaw_data, odom_orientation = odom_data(odom, actual_config)
            # Apply rotation to the trajectory data
            rotated_x, rotated_y = rotate_coordinates(odom_x_data, odom_y_data, rotation_angle)
            all_actual_paths.append(np.column_stack((rotated_x, rotated_y)))
            all_actual_yaws.append(odom_yaw_data + np.radians(rotation_angle))
            all_actual_orientations.append(odom_orientation)
            all_actual_times.append(odom_times)
    
    if len(all_virtual_paths) > 0:
        ref_virtual_path = all_virtual_paths[0]
        ref_virtual_start = ref_virtual_path[0]
        ref_virtual_end = ref_virtual_path[-1]
        virtual_odom_x.append(ref_virtual_path[:,0])
        virtual_odom_y.append(ref_virtual_path[:,1])
        virtual_odom_yaw.append(all_virtual_yaws[0])
        virtual_odom_times_arr.append(all_virtual_times[0])
        virtual_odom_orientation.append(all_virtual_orientations[0])
        # Transform all other paths to match start/end
        for i in range(1, len(all_virtual_paths)):
            curr_path = all_virtual_paths[i]
            curr_start = curr_path[0]
            curr_end = curr_path[-1]
            transformed = transform_path(curr_path, curr_start, curr_end, ref_virtual_start, ref_virtual_end)
            virtual_odom_x.append(transformed[:,0])
            virtual_odom_y.append(transformed[:,1])
            virtual_odom_yaw.append(all_virtual_yaws[i])
            virtual_odom_times_arr.append(all_virtual_times[i])
            virtual_odom_orientation.append(all_virtual_orientations[i])

    if len(all_actual_paths) > 0:
        ref_actual_path = all_actual_paths[0]
        ref_actual_start = ref_actual_path[0]
        ref_actual_end = ref_actual_path[-1]
        actual_odom_x.append(ref_actual_path[:,0])
        actual_odom_y.append(ref_actual_path[:,1])
        actual_odom_yaw.append(all_actual_yaws[0])
        actual_odom_times_arr.append(all_actual_times[0])
        actual_odom_orientation.append(all_actual_orientations[0])
        # Transform all other paths to match start/end
        for i in range(1, len(all_actual_paths)):
            curr_path = all_actual_paths[i]
            curr_start = curr_path[0]
            curr_end = curr_path[-1]
            transformed = transform_path(curr_path, curr_start, curr_end, ref_actual_start, ref_actual_end)
            actual_odom_x.append(transformed[:,0])
            actual_odom_y.append(transformed[:,1])
            actual_odom_yaw.append(all_actual_yaws[i])
            actual_odom_times_arr.append(all_actual_times[i])
            actual_odom_orientation.append(all_actual_orientations[i])

    fig, ax = plt.subplots(figsize=(10, 8))

    # Find max_len from actual paths (if they exist)
    max_len = 0
    if actual_odom_x:
        for odom in actual_odom_x:
            if len(odom) > max_len:
                max_len = len(odom)
    
    # If no actual data, use virtual max_len
    if max_len == 0 and virtual_odom_x:
        for odom in virtual_odom_x:
            if len(odom) > max_len:
                max_len = len(odom)

    scene_list = [s.lower() for s in scene_list] if scene_list else []

    check_actual_cas = ("actual" in scene_list) and robot_name == "cas"
    if check_actual_cas:
        actual_filenames, labels = get_log_filenames('timelog_cas_new.yaml', path_num)
        cas_x, cas_y = get_xy_cas(actual_filenames, rotation_angle)

        if cas_x is not None and cas_y is not None:
            # CAS data returns list of arrays, one per run
            actual_odom_x = cas_x
            actual_odom_y = cas_y
            # No timing/orientation data for CAS
            actual_odom_times_arr = []
            actual_odom_yaw = []
            actual_odom_orientation = []

    
    # # # Check if we have odometry data
    # if not virtual_odom_x and not virtual_odom_y and not actual_odom_x and not actual_odom_y:
    #     print("Error: No odometry data available for plotting.")
    #     return None

    # Process and plot virtual vs actual pairs (or just one type if the other is missing)
    # For CAS, actual_odom_x may be populated directly without sorted_odoms, so check that too
    num_iterations = max(len(virtual_sorted_odoms) if virtual_sorted_odoms else 0, 
                        len(actual_sorted_odoms) if actual_sorted_odoms else 0,
                        len(actual_odom_x) if actual_odom_x else 0,
                        len(virtual_odom_x) if virtual_odom_x else 0)
    
    for i in range(num_iterations):
        # Check if we have both virtual and actual for this iteration
        has_virtual = i < len(virtual_odom_x)
        has_actual = i < len(actual_odom_x)
        
        if has_virtual and has_actual:
            # Both available - align them
            virtual_x = virtual_odom_x[i]
            virtual_y = virtual_odom_y[i]
            actual_x = actual_odom_x[i]
            actual_y = actual_odom_y[i]
            
            virtual_coordinates = np.column_stack((virtual_x, virtual_y))
            actual_coordinates = np.column_stack((actual_x, actual_y))

            # Pad actual data to max_len by repeating last values
            actual_x_padded = pad_to_length(actual_x, max_len)
            actual_y_padded = pad_to_length(actual_y, max_len)
            
            # Check if we have time/yaw/orientation data (not available for CAS)
            # if i < len(actual_odom_times_arr):
            #     actual_times_padded = pad_to_length(actual_odom_times_arr[i], max_len)
            #     actual_yaw_padded = pad_to_length(actual_odom_yaw[i], max_len)
            #     actual_orientation_padded = pad_to_length(actual_odom_orientation[i], max_len)
            # else:
            #     # For CAS data, create placeholder data
            #     actual_times_padded = np.linspace(0, len(actual_x_padded)-1, max_len)
            #     actual_yaw_padded = np.zeros(max_len)
            #     actual_orientation_padded = [{'x': 0, 'y': 0, 'z': 0, 'w': 1}] * max_len
            
            # Resample virtual to match max_len
            virtual_resampled = resample_path(virtual_coordinates, max_len)
            # virtual_times_resampled = np.linspace(virtual_odom_times_arr[i][0], 
            #                                      virtual_odom_times_arr[i][-1], 
            #                                      max_len)
            
            # Align actual to virtual (using padded data)
            actual_coordinates_padded = np.column_stack((actual_x_padded, actual_y_padded))
            actual_aligned = transform_path(actual_coordinates_padded, 
                                           actual_coordinates_padded[0], 
                                           actual_coordinates_padded[-1], 
                                           virtual_resampled[0], 
                                           virtual_resampled[-1])
            
            # Write CSVs for both
            # make_csv(
            #     [virtual_times_resampled],
            #     [virtual_resampled[:,0]],
            #     [virtual_resampled[:,1]],
            #     [actual_yaw_padded],
            #     [actual_orientation_padded],
            #     robot_name,
            #     "virtual",
            #     path_num,
            #     f"{path_name}_virtual_run{i+1}"
            # )

            # make_csv(
            #     [actual_times_padded],
            #     [actual_aligned[:,0]],
            #     [actual_aligned[:,1]],
            #     [actual_yaw_padded],
            #     [actual_orientation_padded],
            #     robot_name,
            #     "actual",
            #     path_num,
            #     f"{path_name}_actual_run{i+1}"
            # )
            # Mark start/end
            start_label = 'Start' if i == 0 else ""
            end_label = 'End' if i == 0 else ""
            ax.plot(virtual_resampled[0][0], virtual_resampled[0][1], 'o', 
                   color=colors[i], markersize=10, 
                   label=start_label, markeredgecolor=colors[i], markeredgewidth=1, zorder=3)
            ax.plot(virtual_resampled[-1][0], virtual_resampled[-1][1], 'x', 
                   color=colors[i], markersize=10, 
                   label=end_label, markeredgecolor=colors[i], markeredgewidth=1, zorder=3)
            
            # Plot both with separated color and linestyle
            ax.plot(virtual_resampled[:,0], virtual_resampled[:,1], 
                   color=colors[i], linestyle=virtual_linestyle, linewidth=2, 
                   label=f'Virtual test {i+1}', zorder=2)
            ax.plot(actual_aligned[:,0], actual_aligned[:,1], 
                   color=colors[i], linestyle=actual_linestyle, linewidth=2, 
                   label=f'Actual test {i+1}', zorder=2)
            
        elif has_virtual and not has_actual:
            # Only virtual available
            virtual_x = virtual_odom_x[i]
            virtual_y = virtual_odom_y[i]
            virtual_coordinates = np.column_stack((virtual_x, virtual_y))
            
            # Resample or pad virtual to max_len
            virtual_processed = resample_path(virtual_coordinates, max_len) if len(virtual_x) < max_len else virtual_coordinates
            virtual_times_processed = np.linspace(virtual_odom_times_arr[i][0], 
                                                 virtual_odom_times_arr[i][-1], 
                                                 len(virtual_processed))
            
            # make_csv(
            #     [virtual_times_processed],
            #     [virtual_processed[:,0]],
            #     [virtual_processed[:,1]],
            #     [pad_to_length(virtual_odom_yaw[i], len(virtual_processed))],
            #     [pad_to_length(virtual_odom_orientation[i], len(virtual_processed))],
            #     robot_name,
            #     "virtual",
            #     path_num,
            #     f"{path_name}_virtual_run{i+1}"
            # )
                        # Mark start/end for virtual only
            start_label = 'Start' if i == 0 else ""
            end_label = 'End' if i == 0 else ""
            ax.plot(virtual_processed[0][0], virtual_processed[0][1], 'o', 
                   color=colors[i], markersize=10, 
                   label=start_label, markeredgecolor=colors[i], markeredgewidth=1, zorder=3)
            ax.plot(virtual_processed[-1][0], virtual_processed[-1][1], 'x', 
                   color=colors[i], markersize=10, 
                   label=end_label, markeredgecolor=colors[i], markeredgewidth=1, zorder=3)
            
            ax.plot(virtual_processed[:,0], virtual_processed[:,1], 
                   color=colors[i], linestyle=virtual_linestyle, linewidth=2, 
                   label=f'{folder_path_names[i] if i < len(folder_path_names) else "Virtual " + str(i+1)}', zorder=2)
            

            
        elif has_actual and not has_virtual:
            # Only actual available
            actual_x = actual_odom_x[i]
            actual_y = actual_odom_y[i]
            actual_coordinates = np.column_stack((actual_x, actual_y))
            
            # Pad actual to max_len
            actual_x_padded = pad_to_length(actual_x, max_len)
            actual_y_padded = pad_to_length(actual_y, max_len)
            
            # Handle CAS data which may not have timing/yaw/orientation arrays
            if i < len(actual_odom_times_arr) and len(actual_odom_times_arr) > 0:
                actual_times_padded = pad_to_length(actual_odom_times_arr[i], max_len)
                actual_yaw_padded = pad_to_length(actual_odom_yaw[i], max_len)
                actual_orientation_padded = pad_to_length(actual_odom_orientation[i], max_len)
            else:
                # For CAS or data without timing info, create placeholder data
                actual_times_padded = np.linspace(0, len(actual_x_padded)-1, max_len)
                actual_yaw_padded = np.zeros(max_len)
                actual_orientation_padded = [{'x': 0, 'y': 0, 'z': 0, 'w': 1}] * max_len
            
            # make_csv(
            #     [actual_times_padded],
            #     [actual_x_padded],
            #     [actual_y_padded],
            #     [actual_yaw_padded],
            #     [actual_orientation_padded],
            #     robot_name,
            #     "actual",
            #     path_num,
            #     f"{path_name}_actual_run{i+1}"
            # )
            
            ax.plot(actual_x_padded, actual_y_padded, 
                   color=colors[i], linestyle=actual_linestyle, linewidth=2, 
                   label='Actual test ' + str(i+1), zorder=2)
            
            # Mark start/end for actual only
            start_label = 'Start' if i == 0 else ""
            end_label = 'End' if i == 0 else ""
            ax.plot(actual_x_padded[0], actual_y_padded[0], 'o', 
                   color=colors[i], markersize=10, 
                   label=start_label, markeredgecolor=colors[i], markeredgewidth=1, zorder=3)
            ax.plot(actual_x_padded[-1], actual_y_padded[-1], 'x', 
                   color=colors[i], markersize=10, 
                   label=end_label, markeredgecolor=colors[i], markeredgewidth=1, zorder=3)
    
    # Try to load and display background image
    if os.path.exists(background_image_path):
        try:
            # Try matplotlib first
            bg_image = mpimg.imread(background_image_path)
            # bg_image = np.fliplr(bg_image)  # Flip image horizontally if needed
        except Exception as e1:
            # If matplotlib fails, try PIL as fallback
            try:
                print(f"Matplotlib failed to load image, trying PIL... ({e1})")
                pil_image = Image.open(background_image_path)
                bg_image = np.array(pil_image)
            except Exception as e2:
                print(f"Error loading background image with PIL: {e2}")
                bg_image = None
        
        if bg_image is not None:
            try:
                # Calculate extent based on star alignment
                # Use first virtual path's start/end points for alignment
                if len(virtual_odom_x) > 0 and len(virtual_odom_y) > 0:
                    # Get first virtual path coordinates
                    first_virtual_x = virtual_odom_x[0]
                    first_virtual_y = virtual_odom_y[0]
                    trajectory_start = (first_virtual_x[0], first_virtual_y[0])
                    trajectory_end = (first_virtual_x[-1], first_virtual_y[-1])
                    
                    # Detect stars
                    image_point_pixels = detect_star_centers(background_image_path)
                    
                    if image_point_pixels and len(image_point_pixels) >= 8:
                        # Define star mapping for each path
                        # Format: (start_star_index, end_star_index) for paths 1-5
                        # for idx, point in enumerate(image_point_pixels):
                        #     print(f"Star {idx+1} pixel coordinates: {point}")
                        # exit()
                        path_points_config = [
                            (1, 5),  # Path 1: star 2 to star 6
                            (2, 6),  # Path 2: star 3 to star 7
                            (7, 0),  # Path 3: star 8 to star 1 (0-indexed, so 7 and 0)
                            (3, 4),  # Path 4: star 4 to star 5
                            (1, 5)   # Path 5: star 2 to star 6
                        ]
                        
                        # Convert path_num to int and get the config for this path
                        path_idx = int(path_num) - 1  # Convert to 0-indexed
                        if 0 <= path_idx < len(path_points_config):
                            start_idx, end_idx = path_points_config[path_idx]
                            
                            extent = map_trajectory_to_stars(
                                trajectory_start_m=trajectory_start,
                                trajectory_end_m=trajectory_end,
                                star_start_px=image_point_pixels[start_idx],
                                star_end_px=image_point_pixels[end_idx],
                                img_width=bg_image.shape[1],
                                img_height=bg_image.shape[0]
                            )
                        else:
                            print(f"Warning: path_num {path_num} out of range, using default extent")
                            extent = [-1.85, 1.15, -8.9, 0.9]
                    else:
                        print(f"Warning: Not enough stars detected ({len(image_point_pixels) if image_point_pixels else 0}), using default extent")
                        extent = [-1.85, 1.15, -8.9, 0.9]
                else:
                    print("Warning: No virtual trajectory data available, using default extent")
                    extent = [-1.85, 1.15, -8.9, 0.9]

                ax.imshow(bg_image,
                            extent=extent,
                            aspect='auto',
                            alpha=0.5,
                            zorder=0,
                            interpolation='bilinear',
                            origin='upper'
                            )
                print(f"Background image loaded from: {background_image_path}")
                print(f"Image extent: {extent}")
                print(f"Trajectory rotated by: {rotation_angle} degrees")
            except Exception as e:
                print(f"Error displaying background image: {e}")

    else:
        print(f"Background image not found at: {background_image_path}")
        print("Continuing without background image...")

    # Set labels and title
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'{path_name} trajectory')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, zorder=1)
    ax.axis('equal')  # Equal aspect ratio for proper visualization
    # Add tight_layout to prevent legend from being cut off
    plt.tight_layout()
    # Save or show the plot
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(save_path, f"path_{path_num}_trajectory.png"), dpi=300, bbox_inches='tight')
        print(f"Trajectory plot saved to: {save_path}/path_{path_num}_trajectory.png")
    else:
        plt.show()
    return fig

def plot_trajectory_cas_actual(path_num):
    actual_odom_times_arr = []
    actual_odom_x = []
    actual_odom_y = []
    actual_odom_yaw = []
    actual_odom_orientation = []

    all_actual_paths = []
    all_actual_yaws = []
    all_actual_times = []
    all_actual_orientations = []

    colors = list(mcolors.BASE_COLORS) + list(mcolors.CSS4_COLORS)

    actual_linestyle = '-'   # solid line for actual

    # ROTATION SETTINGS
    rotation_angle = 180  # Degrees to rotate the trajectory data (change this value)
    # 0 for path 2, 180 for the others

    actual_filenames, labels = get_log_filenames('timelog_cas_new.yaml', path_num)
    cas_x, cas_y = get_xy_cas(actual_filenames, rotation_angle)

    if cas_x is not None and cas_y is not None:
        # CAS data returns list of arrays, one per run
        actual_odom_x = cas_x
        actual_odom_y = cas_y
        # No timing/orientation data for CAS
        actual_odom_times_arr = []
        actual_odom_yaw = []
        actual_odom_orientation = []

    num_iterations = len(actual_odom_x)
    
    max_len = 0
    if actual_odom_x:
        for odom in actual_odom_x:
            if len(odom) > max_len:
                max_len = len(odom)

    for i in range(num_iterations):
        actual_x = actual_odom_x[i]
        actual_y = actual_odom_y[i]
        actual_coordinates = np.column_stack((actual_x, actual_y))
        
        # Pad actual to max_len
        actual_x_padded = pad_to_length(actual_x, max_len)
        actual_y_padded = pad_to_length(actual_y, max_len)
        
        # Handle CAS data which may not have timing/yaw/orientation arrays
        if i < len(actual_odom_times_arr) and len(actual_odom_times_arr) > 0:
            actual_times_padded = pad_to_length(actual_odom_times_arr[i], max_len)
            actual_yaw_padded = pad_to_length(actual_odom_yaw[i], max_len)
            actual_orientation_padded = pad_to_length(actual_odom_orientation[i], max_len)
        else:
            # For CAS or data without timing info, create placeholder data
            actual_times_padded = np.linspace(0, len(actual_x_padded)-1, max_len)
            actual_yaw_padded = np.zeros(max_len)
            actual_orientation_padded = [{'x': 0, 'y': 0, 'z': 0, 'w': 1}] * max_len
        
        ax.plot(actual_x_padded, actual_y_padded, 
                color=colors[i], linestyle=actual_linestyle, linewidth=2, 
                label='Actual test ' + str(i+1), zorder=2)
        
        # Mark start/end for actual only
        start_label = 'Start' if i == 0 else ""
        end_label = 'End' if i == 0 else ""
        ax.plot(actual_x_padded[0], actual_y_padded[0], 'o', 
                color=colors[i], markersize=10, 
                label=start_label, markeredgecolor=colors[i], markeredgewidth=1, zorder=3)
        ax.plot(actual_x_padded[-1], actual_y_padded[-1], 'x', 
                color=colors[i], markersize=10, 
                label=end_label, markeredgecolor=colors[i], markeredgewidth=1, zorder=3)
    
    # Try to load and display background image
    if os.path.exists(background_image_path):
        try:
            # Try matplotlib first
            bg_image = mpimg.imread(background_image_path)
            # bg_image = np.fliplr(bg_image)  # Flip image horizontally if needed
        except Exception as e1:
            # If matplotlib fails, try PIL as fallback
            try:
                print(f"Matplotlib failed to load image, trying PIL... ({e1})")
                pil_image = Image.open(background_image_path)
                bg_image = np.array(pil_image)
            except Exception as e2:
                print(f"Error loading background image with PIL: {e2}")
                bg_image = None
        
        if bg_image is not None:
            try:
                # Calculate extent based on star alignment
                # Use first virtual path's start/end points for alignment
                if len(virtual_odom_x) > 0 and len(virtual_odom_y) > 0:
                    # Get first virtual path coordinates
                    first_virtual_x = virtual_odom_x[0]
                    first_virtual_y = virtual_odom_y[0]
                    trajectory_start = (first_virtual_x[0], first_virtual_y[0])
                    trajectory_end = (first_virtual_x[-1], first_virtual_y[-1])
                    
                    # Detect stars
                    image_point_pixels = detect_star_centers(background_image_path)
                    
                    if image_point_pixels and len(image_point_pixels) >= 8:
                        # Define star mapping for each path
                        # Format: (start_star_index, end_star_index) for paths 1-5
                        # for idx, point in enumerate(image_point_pixels):
                        #     print(f"Star {idx+1} pixel coordinates: {point}")
                        # exit()
                        path_points_config = [
                            (1, 5),  # Path 1: star 2 to star 6
                            (2, 6),  # Path 2: star 3 to star 7
                            (7, 0),  # Path 3: star 8 to star 1 (0-indexed, so 7 and 0)
                            (3, 4),  # Path 4: star 4 to star 5
                            (1, 5)   # Path 5: star 2 to star 6
                        ]
                        
                        # Convert path_num to int and get the config for this path
                        path_idx = int(path_num) - 1  # Convert to 0-indexed
                        if 0 <= path_idx < len(path_points_config):
                            start_idx, end_idx = path_points_config[path_idx]
                            
                            extent = map_trajectory_to_stars(
                                trajectory_start_m=trajectory_start,
                                trajectory_end_m=trajectory_end,
                                star_start_px=image_point_pixels[start_idx],
                                star_end_px=image_point_pixels[end_idx],
                                img_width=bg_image.shape[1],
                                img_height=bg_image.shape[0]
                            )
                        else:
                            print(f"Warning: path_num {path_num} out of range, using default extent")
                            extent = [-1.85, 1.15, -8.9, 0.9]
                    else:
                        print(f"Warning: Not enough stars detected ({len(image_point_pixels) if image_point_pixels else 0}), using default extent")
                        extent = [-1.85, 1.15, -8.9, 0.9]
                else:
                    print("Warning: No virtual trajectory data available, using default extent")
                    extent = [-1.85, 1.15, -8.9, 0.9]

                ax.imshow(bg_image,
                            extent=extent,
                            aspect='auto',
                            alpha=0.5,
                            zorder=0,
                            interpolation='bilinear',
                            origin='upper'
                            )
                print(f"Background image loaded from: {background_image_path}")
                print(f"Image extent: {extent}")
                print(f"Trajectory rotated by: {rotation_angle} degrees")
            except Exception as e:
                print(f"Error displaying background image: {e}")

    else:
        print(f"Background image not found at: {background_image_path}")
        print("Continuing without background image...")

    # Set labels and title
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'{path_name} trajectory')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, zorder=1)
    ax.axis('equal')  # Equal aspect ratio for proper visualization
    # Add tight_layout to prevent legend from being cut off
    plt.tight_layout()
    # Save or show the plot
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(save_path, f"path_{path_num}_trajectory.png"), dpi=300, bbox_inches='tight')
        print(f"Trajectory plot saved to: {save_path}/path_{path_num}_trajectory.png")
    else:
        plt.show()
    return fig