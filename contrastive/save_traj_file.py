import numpy as np
import cv2
from scipy.interpolate import splprep, splev
import matplotlib.pyplot as plt
from queue import PriorityQueue
import pyastar2d
from scipy.ndimage import distance_transform_edt
import h5py
import pyastar2d

def generate_astar_path(start, goal, walkable_mask, thickness=1):
    """Generate A* path without spline smoothing"""
    
    grid = np.where(walkable_mask == 255, 1.0, float('inf')).astype(np.float32)
    path = pyastar2d.astar_path(grid, start, goal, allow_diagonal=True)
    if path is None or len(path) < 2:
        return np.zeros_like(walkable_mask, dtype=np.uint8)
    
    path_mask = np.zeros_like(walkable_mask, dtype=np.uint8)
    # Draw the path
    path = np.array(path)
    
    for i in range(len(path) - 1):
        pt1 = (path[i][1], path[i][0])  # swap coordinates for cv2.line
        pt2 = (path[i+1][1], path[i+1][0])
        cv2.line(path_mask, pt1, pt2, 1, thickness=thickness)
        
    return path_mask


# process_floorplan_with_coverage(floorplan_image, max_paths=10, min_distance=5, coverage_threshold=0.95, decay_factor=0.05, max_decay_distance=5)
def process_floorplan_with_coverage(image_path, max_paths=10, coverage_threshold=0.95, min_distance=5, decay_factor=0.05, max_decay_distance=5):
    
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    walkable_mask = (img > 128).astype(np.uint8) * 255
    walkable_mask = create_buffered_walkable(walkable_mask, wall_buffer=1)
    path_history = np.zeros_like(walkable_mask, dtype=np.uint8)
    total_walkable = np.sum(walkable_mask == 255)
    current_coverage = 0
    all_trajectories = []
    
    for i in range(max_paths):
        prob_mask = create_probability_mask(walkable_mask, path_history, decay_factor, max_decay_distance)
        start, goal = sample_distant_points(prob_mask, min_distance)
        if start is None or goal is None:
            break
        # ! CHANGE THIS AS NEEDED
        # path = generate_smooth_path(start, goal, walkable_mask.copy())
        path = generate_astar_path(start, goal, walkable_mask.copy(), thickness=1)  # Changed this line
        # path = generate_corridor_smooth_path(start, goal, walkable_mask.copy())
        if np.any(path > 0):
            trajectory_coords = np.column_stack(np.where(path > 0))
            all_trajectories.append(trajectory_coords)
            path_history = np.bitwise_or(path_history, path)
            current_coverage = np.sum(path_history > 0) / total_walkable
            if current_coverage >= coverage_threshold:
                # breakpoint()
                print(f"breaking after i: {i}")
                break
    return (img > 128).astype(np.uint8) * 255, all_trajectories, path_history 


def create_probability_mask(walkable_mask, path_history, decay_factor=0.05, max_distance=5):
    
    prob_mask = walkable_mask.astype(float) / 255.0
    
    if np.any(path_history > 0):
        distance = distance_transform_edt(path_history == 0)
        distance = np.minimum(distance, max_distance)
        decay = np.exp(-decay_factor * distance)
        prob_mask *= (1 - decay)
    
    if prob_mask.max() > 0:
        prob_mask /= prob_mask.max()
    
    return prob_mask


def create_path_corridor(walkable_mask, astar_path, corridor_width=5):
    """Create a safe corridor around A* path"""
    corridor = np.zeros_like(walkable_mask)
    # Mark A* path
    for point in astar_path:
        corridor[point[0], point[1]] = 1
    # Dilate to create corridor
    kernel = np.ones((corridor_width*2+1, corridor_width*2+1), np.uint8)
    corridor = cv2.dilate(corridor.astype(np.uint8), kernel)
    # Only keep walkable parts of corridor
    safe_corridor = np.logical_and(corridor > 0, walkable_mask == 255).astype(np.uint8)
    return safe_corridor


def smooth_within_corridor(astar_path, corridor_mask, num_iterations=10):
    
    """Smooth path while staying within safe corridor"""
    
    path = np.array(astar_path, dtype=np.float64)
    for _ in range(num_iterations):
        new_path = path.copy()
        
        # Apply smoothing to interior points
        for i in range(1, len(path) - 1):
            
            # Calculate smoothed position
            smoothed = (path[i-1] + 2*path[i] + path[i+1]) / 4.0
            
            # Check if smoothed position is in corridor
            x, y = int(smoothed[0]), int(smoothed[1])
            if (0 <= x < corridor_mask.shape[0] and
                0 <= y < corridor_mask.shape[1] and
                corridor_mask[x, y] > 0):
                new_path[i] = smoothed
                
        path = new_path
        
    return path.astype(np.int32)


def generate_corridor_smooth_path(start, goal, walkable_mask, corridor_width=5, thickness=1):
    """Generate smooth path using corridor-based approach"""
    
    # Get A* base path
    grid = np.where(walkable_mask == 255, 1.0, float('inf')).astype(np.float32)
    base_path = pyastar2d.astar_path(grid, start, goal, allow_diagonal=True)
    if base_path is None or len(base_path) < 3:
        return np.zeros_like(walkable_mask, dtype=np.uint8)
    # Create safe corridor
    corridor = create_path_corridor(walkable_mask, base_path, corridor_width)
    # Smooth within corridor
    smooth_path = smooth_within_corridor(base_path, corridor)
    # Draw final path
    path_mask = np.zeros_like(walkable_mask, dtype=np.uint8)
    for i in range(len(smooth_path) - 1):
        pt1 = (smooth_path[i][1], smooth_path[i][0])
        pt2 = (smooth_path[i+1][1], smooth_path[i+1][0])
        cv2.line(path_mask, pt1, pt2, 1, thickness=thickness)
    return path_mask


def create_buffered_walkable(walkable_mask, wall_buffer=2):
    
    """Create a walkable mask with thicker walls"""
    kernel = np.ones((wall_buffer*2 + 1, wall_buffer*2 + 1), np.uint8)
    return cv2.erode(walkable_mask, kernel)


def save_floorplan_trajectories(floorplan_path, walkable, trajectories, save_path):
    
    coverage_dict = {}
    temp_mask = np.zeros_like(walkable)
    total_walkable = np.sum(walkable == 255)
    max_coverage = 0
    num_trajectories = len(trajectories)
    
    for i, traj_coords in enumerate(trajectories):
        
        traj_mask = np.zeros_like(walkable)
        traj_mask[traj_coords[:, 0], traj_coords[:, 1]] = 255
        temp_mask = np.bitwise_or(temp_mask, traj_mask)
        coverage = np.sum(temp_mask > 0) / total_walkable
        max_coverage = max(max_coverage, coverage)
        percent = f"{np.round(coverage * 10) / 10:.1f}"
        
        if percent not in coverage_dict:
            coverage_dict[percent] = i + 1
            
    for p in range(1, 11):
        percent = f"{p/10:.1f}"
        
        if percent not in coverage_dict:
            coverage_dict[percent] = num_trajectories
            
    with h5py.File(save_path, 'w') as f:
        
        f.create_dataset('floorplan', data=walkable, compression='gzip')
        traj_group = f.create_group('trajectories')
        
        for i, traj in enumerate(trajectories):
            traj_group.create_dataset(f'traj_{i}', data=traj, compression='gzip')
        coverage_group = f.create_group('coverage_info')
        
        for percent, num_paths in sorted(coverage_dict.items()):
            coverage_group.attrs[percent] = num_paths
            
        f.attrs['num_trajectories'] = num_trajectories
        f.attrs['max_coverage'] = max_coverage


def sample_distant_points(prob_mask, min_distance=5):
    
    flat_prob = prob_mask.flatten()
    valid_indices = np.where(flat_prob > 0)[0]
    if len(valid_indices) == 0:
        return None, None
    probs = flat_prob[valid_indices]
    probs = probs / probs.sum()
    h, w = prob_mask.shape
    start_idx = np.random.choice(valid_indices, 1, p=probs)[0]
    start = np.array([start_idx // w, start_idx % w])
    
    # Create distance mask from start point
    y, x = np.ogrid[-start[0]:h-start[0], -start[1]:w-start[1]]
    distance_mask = x*x + y*y >= min_distance*min_distance
    
    # Update probability mask with distance constraint
    distant_prob_mask = prob_mask.copy()
    distant_prob_mask[~distance_mask] = 0
    flat_distant_prob = distant_prob_mask.flatten()
    valid_distant_indices = np.where(flat_distant_prob > 0)[0]
    
    if len(valid_distant_indices) == 0:
        return start, None
    distant_probs = flat_distant_prob[valid_distant_indices]
    distant_probs = distant_probs / distant_probs.sum()
    goal_idx = np.random.choice(valid_distant_indices, 1, p=distant_probs)[0]
    goal = np.array([goal_idx // w, goal_idx % w])
    
    return start, goal

if __name__ == "__main__":
    
    # floorplan_image = "/mnt/mapdiffusion/data/ldm_data/HouseExpo_resized_256_split/val/0ae2758159846b90ef5dc0ccbf49814c.png"
    floorplan_image = "datasets/bigger_5000_img_Data/train/floorplan/0000.png"
    walkable, paths, _ = process_floorplan_with_coverage(floorplan_image, max_paths=10, min_distance=5, coverage_threshold=0.95, decay_factor=0.05, max_decay_distance=5)
    save_floorplan_trajectories(floorplan_image, walkable, paths, 'floorplan_traj_data.h5')