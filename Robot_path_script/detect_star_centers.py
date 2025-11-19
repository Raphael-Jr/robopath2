import cv2
import numpy as np
import os

def map_trajectory_to_stars(trajectory_start_m, trajectory_end_m, 
                           star_start_px, star_end_px, 
                           img_width, img_height):
    """
    Calculate the extent to map trajectory coordinates (meters) to star positions (pixels).
    
    Args:
        trajectory_start_m: (x, y) start point in meters
        trajectory_end_m: (x, y) end point in meters
        star_start_px: (x, y) pixel coordinates of start star
        star_end_px: (x, y) pixel coordinates of end star
        img_width: Width of image in pixels
        img_height: Height of image in pixels
        
    Returns:
        extent: [x_min, x_max, y_min, y_max] for matplotlib imshow
    """
    # Unpack coordinates
    traj_x_start, traj_y_start = trajectory_start_m
    traj_x_end, traj_y_end = trajectory_end_m
    star_x_start, star_y_start = star_start_px
    star_x_end, star_y_end = star_end_px

    # traj_y_end = -traj_y_end  # Invert y for trajectory to match image coordinates -> doesnt work
    
    # Calculate scale factors (meters per pixel)
    # Distance in meters
    traj_dx = traj_x_end - traj_x_start
    traj_dy = traj_y_end - traj_y_start
    
    # Distance in pixels
    star_dx = star_x_end - star_x_start
    star_dy = star_y_end - star_y_start
    
    # Scale: meters per pixel
    scale_x = traj_dx / star_dx if star_dx != 0 else 1.0
    scale_y = traj_dy / star_dy if star_dy != 0 else 1.0
    
    # print(f"\n{'='*60}")
    # print(f"TRAJECTORY TO STAR MAPPING")
    # print(f"{'='*60}")
    # print(f"Trajectory start (meters): ({traj_x_start:.2f}, {traj_y_start:.2f})")
    # print(f"Trajectory end (meters):   ({traj_x_end:.2f}, {traj_y_end:.2f})")
    # print(f"Star start (pixels):       ({star_x_start:.2f}, {star_y_start:.2f})")
    # print(f"Star end (pixels):         ({star_x_end:.2f}, {star_y_end:.2f})")
    # print(f"\nScale factors:")
    # print(f"  X: {scale_x:.4f} meters/pixel")
    # print(f"  Y: {scale_y:.4f} meters/pixel")
    
    # Calculate extent
    # Note: In matplotlib, y-axis is typically inverted (0 at top)
    # So we need to flip the y calculations
    
    # Map pixel (0, 0) to meter coordinates
    x_min = traj_x_start - (star_x_start * scale_x)
    y_max = traj_y_start + (star_y_start * scale_y)  # Note: + because pixel y is inverted
    
    # Map pixel (width, height) to meter coordinates  
    x_max = x_min + (img_width * scale_x)
    y_min = y_max - (img_height * scale_y)  # Note: - because pixel y is inverted
    
    extent = [x_min, x_max, y_min, y_max]
    
    print(f"\nCalculated extent for matplotlib:")
    print(f"  extent = {extent}")
    print(f"  [x_min={x_min:.2f}, x_max={x_max:.2f}, y_min={y_min:.2f}, y_max={y_max:.2f}]")
    print(f"{'='*60}\n")
    
    return extent

def detect_star_centers(image_path):
    """
    Detect and return the center coordinates of stars in the background image.
    
    Args:
        image_path: Path to the background image
        
    Returns:
        star_centers: List of (x, y) tuples representing star centers in pixel coordinates
    """
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return None
    
    # Set OpenCV to headless mode
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    
    # Load image as grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print(f"Error: Failed to load image")
        return None
    
    # print(f"\n{'='*60}")
    # print(f"STAR CENTER DETECTION")
    # print(f"{'='*60}")
    # print(f"Image: {image_path}")
    # print(f"Image shape: {img.shape[1]} x {img.shape[0]} pixels")
    # print(f"Pixel value range: {img.min()} - {img.max()}")
    
    # Adaptive threshold based on image's actual max value
    max_pixel_value = img.max()
    
    # Try detecting stars at different brightness percentages
    brightness_percentages = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
    min_areas = [20, 30, 50, 100, 200]
    
    best_contours = []
    best_threshold = None
    best_min_area = None
    
    for brightness_pct in brightness_percentages:
        thresh_val = int(max_pixel_value * brightness_pct)
        for min_area in min_areas:
            _, th = cv2.threshold(img, thresh_val, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
            
            # Look for reasonable number of stars (between 4-20)
            if 4 <= len(valid_contours) <= 20:
                best_contours = valid_contours
                best_threshold = thresh_val
                best_min_area = min_area
                break
        if len(best_contours) > 0:
            break
    
    if len(best_contours) == 0:
        print(f"\n❌ No stars detected!")
        print(f"Tried thresholds from {int(max_pixel_value*0.95)} to {int(max_pixel_value*0.70)}")
        return None
    
    # Calculate centroids
    star_centers = []
    for contour in best_contours:
        M = cv2.moments(contour)
        if M['m00'] != 0:
            cx = M['m10'] / M['m00']
            cy = M['m01'] / M['m00']
            star_centers.append((cx, cy))
    
    # Merge nearby stars (stars within merge_distance pixels are considered as one)
    merge_distance = 50  # pixels - adjust this value if needed
    merged_stars = []
    used = [False] * len(star_centers)
    
    for i, (x1, y1) in enumerate(star_centers):
        if used[i]:
            continue
        
        # Find all nearby stars
        cluster_x = [x1]
        cluster_y = [y1]
        used[i] = True
        
        for j, (x2, y2) in enumerate(star_centers):
            if i != j and not used[j]:
                distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                if distance < merge_distance:
                    cluster_x.append(x2)
                    cluster_y.append(y2)
                    used[j] = True
        
        # Calculate average position of the cluster
        avg_x = np.mean(cluster_x)
        avg_y = np.mean(cluster_y)
        merged_stars.append((avg_x, avg_y))
    
    star_centers = merged_stars
    # print(f"\nMerged nearby stars (within {merge_distance}px)")
    # print(f"Final star count after merging: {len(star_centers)}")
    
    # print(f"\n✓ Detection successful!")
    # print(f"Threshold used: {best_threshold} ({best_threshold/max_pixel_value*100:.0f}% of max)")
    # print(f"Minimum area: {best_min_area} pixels")
    # print(f"Number of stars detected: {len(star_centers)}")
    
    # print(f"\n{'='*60}")
    # print(f"STAR CENTER COORDINATES (in pixels)")
    # print(f"{'='*60}")
    # print(f"{'Star #':<10} {'X (pixels)':<15} {'Y (pixels)':<15}")
    # print(f"{'-'*60}")
    
    # for i, (cx, cy) in enumerate(star_centers, 1):
    #     print(f"{i:<10} {cx:<15.2f} {cy:<15.2f}")
    
    # print(f"{'='*60}\n")
    
    # Save visualization
    output_dir = os.path.dirname(image_path)
    if not output_dir:
        output_dir = "."
    
    # Create colored visualization
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # Draw star centers
    for i, (cx, cy) in enumerate(star_centers, 1):
        # Draw circle at center
        cv2.circle(img_color, (int(cx), int(cy)), 10, (0, 0, 255), 2)
        # Draw cross
        cv2.drawMarker(img_color, (int(cx), int(cy)), (0, 255, 0), 
                      cv2.MARKER_CROSS, 20, 2)
        # Add label
        cv2.putText(img_color, f"{i}", (int(cx)+15, int(cy)-15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    vis_path = os.path.join(output_dir, "star_centers_visualization.png")
    cv2.imwrite(vis_path, img_color)
    print(f"Visualization saved to: {vis_path}\n")
    
    return star_centers


if __name__ == "__main__":
    # Default background image path
    background_image_path = "/opt/nas_data/Robot_paths/data/bg-cropped.png"
    
    # Allow command line argument
    import sys
    if len(sys.argv) > 1:
        background_image_path = sys.argv[1]
    
    star_centers = detect_star_centers(background_image_path)
    
    if star_centers:
        print(f"Example usage in code:")
        print(f"star_centers = {star_centers}")
