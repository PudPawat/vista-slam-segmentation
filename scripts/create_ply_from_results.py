#!/usr/bin/env python3
"""
Create PLY file from saved SLAM results without requiring open3d.
This script reconstructs the point cloud from saved depths, images, poses, and scales.
"""

import numpy as np
import argparse
import os
import torch

def compute_local_pointclouds(depths, intrinsics):
    """Compute point clouds from depth maps and intrinsics."""
    N, H, W = depths.shape
    device = depths.device if isinstance(depths, torch.Tensor) else 'cpu'
    
    if isinstance(depths, np.ndarray):
        depths = torch.from_numpy(depths).float()
    if isinstance(intrinsics, np.ndarray):
        intrinsics = torch.from_numpy(intrinsics).float()
    
    # Create meshgrid
    y, x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    ones = torch.ones_like(x)
    pix_coords = torch.stack((x, y, ones), dim=-1).float()  # (H, W, 3)
    pix_coords = pix_coords.reshape(-1, 3)  # (H*W, 3)
    
    if intrinsics.ndim == 2:
        K_inv = torch.inverse(intrinsics)
        cam_coords = torch.matmul(K_inv, pix_coords.T).T
        cam_coords = cam_coords.reshape(1, H, W, 3).repeat(N, 1, 1, 1)
    else:
        K_inv = torch.inverse(intrinsics)
        pix_coords = pix_coords[None, :, :, None]
        pix_coords = pix_coords.expand(N, -1, -1, -1)
        cam_coords = torch.matmul(K_inv[:, None], pix_coords)
        cam_coords = cam_coords.squeeze(-1).reshape(N, H, W, 3)
    
    cam_coords = cam_coords * depths[..., None]
    return cam_coords

def write_ply(points, colors, filename):
    """Write PLY file in ASCII format."""
    n_points = len(points)
    
    with open(filename, 'w') as f:
        # Header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n_points}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        
        # Data
        for i in range(n_points):
            x, y, z = points[i]
            r, g, b = colors[i]
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")

def main():
    parser = argparse.ArgumentParser(description="Create PLY file from SLAM results")
    parser.add_argument("input_folder", type=str, help="Path to folder containing SLAM results")
    parser.add_argument("--output", type=str, default=None, help="Output PLY file path (default: input_folder/pointcloud.ply)")
    args = parser.parse_args()
    
    input_folder = args.input_folder
    output_path = args.output if args.output else os.path.join(input_folder, "pointcloud.ply")
    
    # Load required files
    print(f"Loading data from {input_folder}...")
    
    depths = np.load(os.path.join(input_folder, "depths.npy"))
    images = np.load(os.path.join(input_folder, "images.npy"))
    poses = np.load(os.path.join(input_folder, "trajectory.npy"))
    scales = np.load(os.path.join(input_folder, "scales.npy"))
    intrinsics = np.load(os.path.join(input_folder, "intrinsics.npy"))
    
    # Load confidence masks
    confs_npz = np.load(os.path.join(input_folder, "confs.npz"), allow_pickle=True)
    confs = confs_npz['confs']
    conf_thres = confs_npz['thres']
    masks = confs > conf_thres
    
    print(f"Loaded {depths.shape[0]} keyframes")
    print(f"Image shape: {images.shape}")
    print(f"Depth shape: {depths.shape}")
    
    # Convert to torch tensors
    depths_t = torch.from_numpy(depths).float()
    intrinsics_t = torch.from_numpy(intrinsics).float()
    if intrinsics_t.ndim == 2:
        intrinsics_t = intrinsics_t.unsqueeze(0).repeat(depths_t.shape[0], 1, 1)
    scales_t = torch.from_numpy(scales).float()
    poses_t = torch.from_numpy(poses).float()
    
    # Scale depths
    scaled_depths = depths_t * scales_t.unsqueeze(-1)
    
    # Compute local point clouds
    print("Computing point clouds...")
    local_points = compute_local_pointclouds(scaled_depths, intrinsics_t)
    
    # Transform to world coordinates
    N, H, W, _ = local_points.shape
    local_points_flat = local_points.view(N, -1, 3)
    ones = torch.ones(N, local_points_flat.shape[1], 1)
    points_hom = torch.cat([local_points_flat, ones], dim=-1)
    world_points_hom = torch.bmm(points_hom.float(), poses_t.transpose(1, 2).float())
    world_points = world_points_hom[..., :3].view(N, H, W, 3)
    
    # Apply masks and flatten
    points = world_points[masks].cpu().numpy()
    # images is already numpy in [0,1] range, convert to [0,255] for PLY
    colors = (images[masks] * 255).astype(np.uint8)
    
    print(f"Total points: {len(points)}")
    print(f"Writing PLY file to {output_path}...")
    
    # Write PLY file
    write_ply(points, colors, output_path)
    
    print(f"✓ PLY file created: {output_path}")

if __name__ == "__main__":
    main()

