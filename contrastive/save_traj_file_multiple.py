import os
import numpy as np
import cv2
import h5py
import multiprocessing
from tqdm import tqdm
from functools import partial

# Import the necessary functions from your existing script
from save_traj_file import (
    process_floorplan_with_coverage,
    save_floorplan_trajectories,
    # read_and_verify
)

def process_single_floorplan(floorplan_path, output_dir, max_paths=50):
    
    # Extract filename without extension
    filename = os.path.splitext(os.path.basename(floorplan_path))[0]
    
    # Process floorplan
    walkable, trajectories, combined_path= process_floorplan_with_coverage(floorplan_path, max_paths=max_paths, coverage_threshold=0.95, min_distance=5, decay_factor=0.05, max_decay_distance=5) #max_paths=10, coverage_threshold=0.95, min_distance=5, decay_factor=0.05, max_decay_distance=5
    
    # Save trajectories to h5 file
    h5_path = os.path.join(output_dir, f"{filename}.h5")
    save_floorplan_trajectories(floorplan_path, walkable, trajectories, h5_path)
    
    # Create combined visualization
    combined_path = np.zeros_like(walkable)
    
    for traj in trajectories:
        traj_mask = np.zeros_like(walkable)
        traj_mask[traj[:, 0], traj[:, 1]] = 255
        combined_path = np.bitwise_or(combined_path, traj_mask)
        
    b = (walkable/255).copy()
    b = np.repeat(b[..., None], 3, axis=2)
    indices = (combined_path != 0)
    b[..., 0][indices] = 1  # Red color for paths
    b[..., 1][indices] = 0
    b[..., 2][indices] = 0
    
    # Save combined visualization
    vis_path = os.path.join(output_dir, f"{filename}_combined.png")
    cv2.imwrite(vis_path, b*255)
    
    return h5_path, vis_path


def process_floorplans(input_dir, output_dir, max_paths=50, num_processes=None):
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    floorplan_files = [f for f in os.listdir(input_dir) if f.endswith('.png')]
    
    if num_processes is None:
        num_processes = multiprocessing.cpu_count()
    pool = multiprocessing.Pool(processes=num_processes)
    process_func = partial(process_single_floorplan, output_dir=output_dir, max_paths=max_paths)
    results = list(tqdm(pool.imap(process_func, [os.path.join(input_dir, f) for f in floorplan_files]),
                        total=len(floorplan_files),
                        desc="Processing floorplans"))
    
    pool.close()
    pool.join()
    return results


if __name__ == "__main__":
    input_dir = 'neural_astar/HouseExpo_resized/train/' # 'contrastive/datasets/overfitData/train/floorplan/' #  #'datasets/overfitData/train/floorplan
    output_dir = 'contrastive/datasets/Full_HouseExpo_Data/train/' #'contrastive/datasets/overfitData_New/' # 
    max_paths = 100
    num_processes = None  # Set to a specific number if you want to limit the number of processes
    results = process_floorplans(input_dir=input_dir, output_dir=output_dir, max_paths=max_paths, num_processes=num_processes)





