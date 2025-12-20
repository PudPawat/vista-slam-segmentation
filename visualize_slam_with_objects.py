#!/usr/bin/env python3
"""
Visualize SLAM point cloud and virtual object map together in Rerun.
Combines the full SLAM point cloud with object locations and attributes.
"""

import numpy as np
import os
import argparse
import rerun as rr
from vista_slam.utils.slam_utils import FontColor, print_msg, compute_local_pointclouds
import torch

print = print_msg


def load_slam_pointcloud(slam_output_folder):
    """Load SLAM point cloud data."""
    print(f"Loading SLAM point cloud from {slam_output_folder}...", color=FontColor.INFO)
    
    depths = np.load(os.path.join(slam_output_folder, "depths.npy"))
    images = np.load(os.path.join(slam_output_folder, "images.npy"))
    poses = np.load(os.path.join(slam_output_folder, "trajectory.npy"))
    scales = np.load(os.path.join(slam_output_folder, "scales.npy"))
    intrinsics = np.load(os.path.join(slam_output_folder, "intrinsics.npy"))
    
    # Load confidence masks
    confs_npz = np.load(os.path.join(slam_output_folder, "confs.npz"), allow_pickle=True)
    confs = confs_npz['confs']
    conf_thres = confs_npz['thres']
    masks = confs > conf_thres
    
    # Convert to torch tensors
    depths_t = torch.from_numpy(depths).float()
    intrinsics_t = torch.from_numpy(intrinsics).float()
    if intrinsics_t.ndim == 2:
        intrinsics_t = intrinsics_t.unsqueeze(0).repeat(depths_t.shape[0], 1, 1)
    scales_t = torch.from_numpy(scales).float()
    poses_t = torch.from_numpy(poses).float()
    
    # Build point cloud (same as SLAM)
    scaled_depths = depths_t * scales_t.unsqueeze(-1)
    local_points = compute_local_pointclouds(scaled_depths, intrinsics_t)
    
    N, H, W, _ = local_points.shape
    local_points_flat = local_points.view(N, -1, 3)
    ones = torch.ones(N, local_points_flat.shape[1], 1, device=local_points.device)
    points_hom = torch.cat([local_points_flat, ones], dim=-1)
    world_points_hom = torch.bmm(points_hom.float(), poses_t.transpose(1, 2).float())
    world_points = world_points_hom[..., :3].view(N, H, W, 3)
    
    # Get colors
    if images.min() < 0:
        images_normalized = (images + 1.0) / 2.0
    else:
        images_normalized = images if images.max() <= 1.0 else images / 255.0
    
    # Flatten point cloud
    all_points = []
    all_colors = []
    
    for i in range(len(world_points)):
        points = world_points[i].cpu().numpy()
        colors = images_normalized[i]
        mask = masks[i]
        
        points_flat = points[mask]
        colors_flat = colors[mask]
        
        all_points.append(points_flat)
        all_colors.append(colors_flat)
    
    all_points = np.concatenate(all_points, axis=0)
    all_colors = np.concatenate(all_colors, axis=0)
    
    print(f"Loaded {len(all_points)} SLAM points", color=FontColor.INFO)
    
    return all_points, all_colors


def load_virtual_objects(virtual_list_path):
    """Load virtual objects from text file."""
    print(f"Loading virtual objects from {virtual_list_path}...", color=FontColor.INFO)
    
    objects = []
    
    with open(virtual_list_path, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith('=') or line.startswith('Virtual') or line.startswith('Total'):
            continue
        
        # Parse line: "1. remote metallic gray small location (1.16, 0.37, 1.96)"
        try:
            # Extract object ID
            if '. ' not in line:
                continue
            
            parts = line.split('. ', 1)
            obj_id = int(parts[0])
            rest = parts[1]
            
            # Extract location
            if 'location (' in rest:
                loc_start = rest.find('location (')
                before_loc = rest[:loc_start].strip()
                loc_str = rest[loc_start + len('location ('):].rstrip(')')
                loc_parts = loc_str.split(', ')
                location = np.array([float(x) for x in loc_parts])
            else:
                continue
            
            # Parse class name and attributes
            # Format: "class_name material color size"
            before_loc_parts = before_loc.split()
            if len(before_loc_parts) < 1:
                continue
            
            class_name = before_loc_parts[0]
            attributes = {}
            
            # Try to extract attributes (material, color, size)
            if len(before_loc_parts) > 1:
                # Common materials
                materials = ['wood', 'wooden', 'metal', 'metallic', 'plastic', 'glass', 
                           'fabric', 'cloth', 'leather', 'ceramic', 'stone', 'concrete',
                           'paper', 'cardboard', 'foam', 'rubber', 'synthetic']
                # Common colors
                colors = ['black', 'white', 'red', 'blue', 'green', 'yellow', 'orange',
                         'purple', 'pink', 'brown', 'gray', 'grey', 'beige', 'tan',
                         'silver', 'gold', 'bronze', 'transparent', 'clear']
                # Common sizes
                sizes = ['tiny', 'small', 'medium', 'large', 'huge', 'enormous', 'big',
                        'little', 'mini', 'giant', 'massive']
                
                for part in before_loc_parts[1:]:
                    if part in materials:
                        attributes['material'] = part
                    elif part in colors:
                        attributes['color'] = part
                    elif part in sizes:
                        attributes['size'] = part
            
            objects.append({
                'obj_id': obj_id,
                'class_name': class_name,
                'location': location,
                'attributes': attributes
            })
        except Exception as e:
            # Skip lines that can't be parsed
            continue
    
    print(f"Loaded {len(objects)} virtual objects", color=FontColor.INFO)
    return objects


def visualize_combined(slam_points, slam_colors, virtual_objects, output_path=None):
    """
    Visualize SLAM point cloud and virtual objects together.
    
    Args:
        slam_points: (N, 3) SLAM point cloud
        slam_colors: (N, 3) SLAM point colors
        virtual_objects: List of virtual object dictionaries
        output_path: Optional path to save Rerun recording
    """
    print("Creating combined visualization...", color=FontColor.INFO)
    
    if output_path:
        rr.init("SLAM Point Cloud + Virtual Object Map", spawn=False)
        rr.save(output_path)
        print(f"Saving visualization to {output_path}...", color=FontColor.INFO)
    else:
        rr.init("SLAM Point Cloud + Virtual Object Map", spawn=True)
    
    rr.log("/world", rr.Transform3D())
    rr.log("/world/slam_pointcloud", rr.Transform3D())
    rr.log("/world/virtual_objects", rr.Transform3D())
    
    # Log SLAM point cloud (downsampled if too large)
    if len(slam_points) > 1000000:
        print("Downsampling SLAM point cloud for visualization...", color=FontColor.INFO)
        indices = np.random.choice(len(slam_points), 1000000, replace=False)
        slam_points_viz = slam_points[indices]
        slam_colors_viz = slam_colors[indices]
    else:
        slam_points_viz = slam_points
        slam_colors_viz = slam_colors
    
    rr.log(
        "/world/slam_pointcloud/points",
        rr.Points3D(
            positions=slam_points_viz,
            colors=(slam_colors_viz * 255).astype(np.uint8),
            radii=0.01
        )
    )
    
    # Log virtual objects
    import random
    random.seed(42)
    class_colors = {}
    
    for obj in virtual_objects:
        if obj['class_name'] not in class_colors:
            color = [random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)]
            class_colors[obj['class_name']] = color
    
    for obj in virtual_objects:
        obj_topic = f"/world/virtual_objects/{obj['class_name']}_{obj['obj_id']}"
        
        # Log object location (larger point to make it visible)
        rr.log(
            obj_topic + "/location",
            rr.Points3D(
                positions=[obj['location']],
                colors=[class_colors[obj['class_name']]],
                radii=0.15  # Larger radius for visibility
            )
        )
        
        # Log text label with attributes
        attrs = obj['attributes']
        label_parts = [f"{obj['class_name']} (#{obj['obj_id']})"]
        label_parts.append(f"Location: ({obj['location'][0]:.2f}, {obj['location'][1]:.2f}, {obj['location'][2]:.2f})")
        
        if attrs.get('material', 'unknown') != 'unknown':
            label_parts.append(f"Material: {attrs['material']}")
        if attrs.get('color', 'unknown') != 'unknown':
            label_parts.append(f"Color: {attrs['color']}")
        if attrs.get('size', 'unknown') != 'unknown':
            label_parts.append(f"Size: {attrs['size']}")
        
        label_text = "\n".join(label_parts)
        
        rr.log(
            obj_topic + "/label",
            rr.TextLog(
                label_text,
                level=rr.TextLogLevel.INFO
            )
        )
    
    print("Combined visualization ready.", color=FontColor.INFO)
    if output_path:
        print(f"Recording saved to {output_path}", color=FontColor.INFO)
    else:
        print("Close Rerun window or press Ctrl+C to exit.", color=FontColor.INFO)


def main():
    parser = argparse.ArgumentParser(
        description="Visualize SLAM point cloud and virtual object map together"
    )
    parser.add_argument("--slam_output", type=str,
                       default="output/slam_results",
                       help="Path to SLAM output folder")
    parser.add_argument("--virtual_list", type=str,
                       default="output/slam_results/objects_yolo_world/virtual_object_list.txt",
                       help="Path to virtual object list .txt file")
    parser.add_argument("--output", type=str, default=None,
                       help="Output .rrd file path (default: slam_output/combined_visualization.rrd)")
    parser.add_argument("--vis", action="store_true",
                       help="Show live visualization")
    parser.add_argument("--vis_save", action="store_true",
                       help="Save visualization recording")
    parser.add_argument("--downsample", type=float, default=1.0,
                       help="Downsample factor for SLAM point cloud (0.0-1.0, default: 1.0 = no downsampling)")
    
    args = parser.parse_args()
    
    # Set output path
    if args.output is None:
        args.output = os.path.join(args.slam_output, "combined_visualization.rrd")
    
    # Load SLAM point cloud
    slam_points, slam_colors = load_slam_pointcloud(args.slam_output)
    
    # Apply downsampling if requested
    if args.downsample < 1.0:
        num_points = int(len(slam_points) * args.downsample)
        indices = np.random.choice(len(slam_points), num_points, replace=False)
        slam_points = slam_points[indices]
        slam_colors = slam_colors[indices]
        print(f"Downsampled to {len(slam_points)} points", color=FontColor.INFO)
    
    # Load virtual objects
    virtual_objects = load_virtual_objects(args.virtual_list)
    
    # Visualize
    if args.vis or args.vis_save:
        visualize_combined(
            slam_points,
            slam_colors,
            virtual_objects,
            output_path=args.output if args.vis_save else None
        )
    else:
        print("Use --vis or --vis_save to visualize", color=FontColor.WARNING)
    
    print("Done!", color=FontColor.INFO)


if __name__ == "__main__":
    main()


