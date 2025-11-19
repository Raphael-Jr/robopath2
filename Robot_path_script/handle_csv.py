import csv
import os

def get_csv_data(odom_times, odom_x, odom_y, odom_yaw, odom_orientation):
    result = []
    timestamp = odom_times
    x = odom_x
    y = odom_y
    yaw = odom_yaw
    orientation = odom_orientation
    result.append((timestamp, x, y, yaw, orientation))

    return result

def make_csv(odom_times_arr, odom_x, odom_y, odom_yaw, odom_orientation, bot_name, virtual_or_actual, path_num, path_name):
    """Write odometry data to CSV file."""
    if not os.path.exists(f"{bot_name}_csv/{virtual_or_actual}/{path_num}"):
        os.makedirs(f"{bot_name}_csv/{virtual_or_actual}/{path_num}")
    with open(f"{bot_name}_csv/{virtual_or_actual}/{path_num}/path_{path_name}.csv", "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        header = [
            "timestamp",
            "x",
            "y",
            "yaw",
            "qx",
            "qy",
            "qz",
            "qw",
        ]
        writer.writerow(header)

        # Iterate through each path
        for path_idx in range(len(odom_times_arr)):
            times = odom_times_arr[path_idx]
            x_vals = odom_x[path_idx]
            y_vals = odom_y[path_idx]
            yaw_vals = odom_yaw[path_idx]
            orientations = odom_orientation[path_idx]

            # Write each data point for this path
            for i in range(len(times)):
                t = times[i]
                x = x_vals[i]
                y = y_vals[i]
                yaw = yaw_vals[i]
                
                # Extract quaternion components from orientation dict
                qx = orientations[i]['x']
                qy = orientations[i]['y']
                qz = orientations[i]['z']
                qw = orientations[i]['w']
                
                writer.writerow([t, x, y, yaw, qx, qy, qz, qw])
            
            # Add a blank line between paths for readability
            if path_idx < len(odom_times_arr) - 1:
                writer.writerow([])
    
    print(f"CSV data written to: f{bot_name}_csv/{virtual_or_actual}/{path_num}/path_{path_name}.csv")