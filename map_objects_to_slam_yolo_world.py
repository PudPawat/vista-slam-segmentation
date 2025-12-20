#!/usr/bin/env python3
"""
Map objects to SLAM point cloud using YOLO-World (better than YOLO+CLIP).
YOLO-World provides better attribute extraction and open-vocabulary detection.
Runs as a separate process after SLAM is complete.
"""

import torch
import numpy as np
from vista_slam.utils.slam_utils import FontColor, print_msg, compute_local_pointclouds
from vista_slam.yolo_world_segmentation import create_yolo_world_segmentation
from vista_slam.object_mapper import Object3D
import cv2
import argparse
import os
import tqdm
import rerun as rr

print = print_msg


def load_slam_results(slam_output_folder):
    """
    Load SLAM results from output folder.
    
    Returns:
        Dictionary with depths, images, poses, scales, intrinsics, confs
    """
    print(f"Loading SLAM results from {slam_output_folder}...", color=FontColor.INFO)
    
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
    
    print(f"Loaded {len(images)} keyframes", color=FontColor.INFO)
    print(f"  Depths shape: {depths.shape}", color=FontColor.INFO)
    print(f"  Images shape: {images.shape}", color=FontColor.INFO)
    print(f"  Poses shape: {poses.shape}", color=FontColor.INFO)
    
    return {
        'depths': depths,
        'images': images,
        'poses': poses,
        'scales': scales,
        'intrinsics': intrinsics,
        'confs': confs,
        'masks': masks,
        'conf_thres': conf_thres
    }


def build_slam_pointcloud(slam_data, device="cuda"):
    """
    Build SLAM point cloud from depths, poses, and intrinsics.
    Uses the same method as SLAM's save_data_all.
    
    Returns:
        world_points: (N, H, W, 3) point cloud in world coordinates
        point_colors: (N, H, W, 3) RGB colors for each point
        valid_masks: (N, H, W) boolean masks for valid points
    """
    print("Building SLAM point cloud...", color=FontColor.INFO)
    
    depths = slam_data['depths']
    images = slam_data['images']
    poses = slam_data['poses']
    scales = slam_data['scales']
    intrinsics = slam_data['intrinsics']
    masks = slam_data['masks']
    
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
    local_points = compute_local_pointclouds(scaled_depths, intrinsics_t)
    
    # Transform to world coordinates
    # Use EXACT same method as SLAM's save_data_all (line 384-391)
    N, H, W, _ = local_points.shape
    local_points_flat = local_points.view(N, -1, 3)
    ones = torch.ones(N, local_points_flat.shape[1], 1, device=local_points.device)
    points_hom = torch.cat([local_points_flat, ones], dim=-1)  # (N, H*W, 4)
    
    # Transform to world: use poses.transpose(1, 2) exactly like SLAM does
    world_points_hom = torch.bmm(points_hom.float(), poses_t.transpose(1, 2).float())  # (N, H*W, 4)
    world_points = world_points_hom[..., :3].view(N, H, W, 3)
    
    # Get colors from images
    if images.min() < 0:  # Normalized to [-1, 1]
        images_normalized = (images + 1.0) / 2.0
    else:
        images_normalized = images if images.max() <= 1.0 else images / 255.0
    
    # Ensure images are in (N, H, W, 3) format
    if images_normalized.ndim == 4 and images_normalized.shape[3] == 3:
        point_colors = images_normalized
    else:
        point_colors = images_normalized
    
    # Move to CPU and convert to numpy
    world_points = world_points.cpu().numpy()
    point_colors = point_colors
    valid_masks = masks
    
    return world_points, point_colors, valid_masks


def map_objects_to_pointcloud(objects, world_points, point_colors, valid_masks, frame_idx, image_shape=None):
    """
    Map 2D object detections to 3D point cloud for a specific frame.
    Uses the exact same point cloud that SLAM generates.
    
    Args:
        objects: List of object dictionaries from YOLO-World
        world_points: (H, W, 3) point cloud in world coordinates for this frame (from SLAM)
        point_colors: (H, W, 3) RGB colors for this frame
        valid_masks: (H, W) boolean mask for valid points (from SLAM confidence)
        frame_idx: Frame index
        image_shape: Original image shape (H, W) for mask resizing
    
    Returns:
        List of Object3D objects with updated 3D points from SLAM point cloud
    """
    mapped_objects = []
    
    for obj_dict in objects:
        # Get 2D mask from YOLO-World
        mask_2d = obj_dict['mask']
        
        # YOLO-World mask should already be at SLAM resolution (224x224) since we resized image before YOLO
        # But verify and resize if needed (for safety)
        if mask_2d.shape != world_points.shape[:2]:
            # Resize YOLO-World mask to match SLAM point cloud resolution exactly
            # Use nearest neighbor to preserve mask boundaries
            mask_2d_resized = cv2.resize(
                mask_2d.astype(np.uint8), 
                (world_points.shape[1], world_points.shape[0]),  # (W, H)
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        else:
            mask_2d_resized = mask_2d
        
        # Verify mask and point cloud are aligned
        assert mask_2d_resized.shape == world_points.shape[:2], \
            f"Mask shape {mask_2d_resized.shape} doesn't match point cloud shape {world_points.shape[:2]}"
        
        # Combine YOLO-World mask with SLAM's valid mask (confidence threshold)
        # This ensures we only use points that SLAM considers valid
        combined_mask = mask_2d_resized & valid_masks
        
        # Get 3D points from SLAM's point cloud (exact same points SLAM uses)
        object_points_3d = world_points[combined_mask]
        
        if len(object_points_3d) < 10:  # Minimum points
            continue
        
        # Create Object3D with attributes from YOLO-World
        attributes = obj_dict.get('attributes', {})
        
        # Store attributes in view_name or create extended class name
        extended_class_name = obj_dict.get('description', obj_dict['class_name'])
        
        obj = Object3D(
            class_id=int(obj_dict['class_id']),
            class_name=obj_dict['class_name'],
            confidence=float(obj_dict['confidence']),
            center_3d=np.median(object_points_3d, axis=0),  # Use median for robustness
            bbox_2d=np.array(obj_dict['bbox']),
            mask_2d=None,  # Not needed after mapping
            points_3d=object_points_3d,
            frame_idx=frame_idx,
            view_name=f"frame_{frame_idx:06d}_{extended_class_name.replace(' ', '_')}"
        )
        
        # Store attributes as additional metadata (add as attributes to the object)
        # We'll access these when saving
        obj._attributes = attributes  # Use _ prefix to avoid conflicts
        obj._description = extended_class_name
        
        mapped_objects.append(obj)
    
    return mapped_objects


def visualize_object_map(objects_by_frame, world_points_all, point_colors_all, valid_masks_all, output_path=None):
    """
    Visualize object map in Rerun.
    
    Args:
        objects_by_frame: Dict mapping frame_idx to list of Object3D objects
        world_points_all: (N, H, W, 3) all point clouds
        point_colors_all: (N, H, W, 3) all colors
        valid_masks_all: (N, H, W) all valid masks
        output_path: Optional path to save Rerun recording
    """
    if output_path:
        rr.init("Object Map with Attributes in SLAM Point Cloud", spawn=False)
        rr.save(output_path)
        print(f"Saving visualization to {output_path}...", color=FontColor.INFO)
    else:
        rr.init("Object Map with Attributes in SLAM Point Cloud", spawn=True)
    
    rr.log("/world", rr.Transform3D())
    rr.log("/world/pointcloud", rr.Transform3D())
    rr.log("/world/objects", rr.Transform3D())
    
    # Flatten all point clouds
    all_points = []
    all_colors = []
    
    for i in range(len(world_points_all)):
        points = world_points_all[i]
        colors = point_colors_all[i]
        mask = valid_masks_all[i]
        
        points_flat = points[mask]
        colors_flat = colors[mask]
        
        all_points.append(points_flat)
        all_colors.append(colors_flat)
    
    if len(all_points) > 0:
        all_points = np.concatenate(all_points, axis=0)
        all_colors = np.concatenate(all_colors, axis=0)
        
        # Downsample if too many points
        if len(all_points) > 1000000:
            indices = np.random.choice(len(all_points), 1000000, replace=False)
            all_points = all_points[indices]
            all_colors = all_colors[indices]
        
        # Log point cloud
        rr.log(
            "/world/pointcloud/points",
            rr.Points3D(
                positions=all_points,
                colors=(all_colors * 255).astype(np.uint8),
                radii=0.01
            )
        )
    
    # Log objects with attributes
    import random
    random.seed(42)
    class_colors = {}
    
    # Flatten all objects
    all_objects = []
    for frame_idx, objects in objects_by_frame.items():
        all_objects.extend(objects)
    
    for obj in all_objects:
        # Use description if available, otherwise class name
        display_name = getattr(obj, '_description', obj.class_name)
        
        if obj.class_name not in class_colors:
            color = [random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)]
            class_colors[obj.class_name] = color
    
    for i, obj in enumerate(all_objects):
        display_name = getattr(obj, '_description', obj.class_name)
        obj_topic = f"/world/objects/{obj.class_name}_{i}"
        
        # Log object center
        rr.log(
            obj_topic + "/center",
            rr.Points3D(
                positions=[obj.center_3d],
                colors=[class_colors[obj.class_name]],
                radii=0.05
            )
        )
        
        # Log object points (downsampled)
        points = obj.points_3d
        if len(points) > 1000:
            indices = np.random.choice(len(points), 1000, replace=False)
            points = points[indices]
        
        if len(points) > 0:
            rr.log(
                obj_topic + "/points",
                rr.Points3D(
                    positions=points,
                    colors=[class_colors[obj.class_name]],
                    radii=0.02
                )
            )
        
        # Log text label with attributes
        attributes = getattr(obj, '_attributes', {})
        color_attr = attributes.get('color', 'unknown')
        size_attr = attributes.get('size', 'unknown')
        material_attr = attributes.get('material', 'unknown')
        
        label_text = f"{display_name}\n"
        if color_attr != 'unknown':
            label_text += f"Color: {color_attr}\n"
        if size_attr != 'unknown':
            label_text += f"Size: {size_attr}\n"
        if material_attr != 'unknown':
            label_text += f"Material: {material_attr}"
        
        rr.log(
            obj_topic + "/label",
            rr.TextLog(
                label_text,
                level=rr.TextLogLevel.INFO
            )
        )
    
    print("Visualization ready. Close Rerun window or press Ctrl+C to exit.", color=FontColor.INFO)
    if output_path:
        print(f"Recording saved to {output_path}", color=FontColor.INFO)


def save_objects_with_attributes(objects_by_frame, output_folder, slam_data):
    """
    Save objects with attributes to NPZ file.
    
    Args:
        objects_by_frame: Dict mapping frame_idx to list of Object3D objects
        output_folder: Output folder path
        slam_data: SLAM data dictionary
    """
    print(f"Saving objects with attributes to {output_folder}...", color=FontColor.INFO)
    
    # Flatten all objects
    all_objects = []
    for frame_idx, objects in objects_by_frame.items():
        all_objects.extend(objects)
    
    if len(all_objects) == 0:
        print("No objects to save!", color=FontColor.WARNING)
        return
    
    # Extract data
    class_ids = np.array([obj.class_id for obj in all_objects])
    class_names = np.array([obj.class_name for obj in all_objects])
    confidences = np.array([obj.confidence for obj in all_objects])
    centers_3d = np.array([obj.center_3d for obj in all_objects])
    bboxes_2d = np.array([obj.bbox_2d for obj in all_objects])
    frame_indices = np.array([obj.frame_idx for obj in all_objects])
    view_names = np.array([obj.view_name for obj in all_objects])
    
    # Extract attributes
    colors = np.array([getattr(obj, '_attributes', {}).get('color', 'unknown') for obj in all_objects])
    sizes = np.array([getattr(obj, '_attributes', {}).get('size', 'unknown') for obj in all_objects])
    materials = np.array([getattr(obj, '_attributes', {}).get('material', 'unknown') for obj in all_objects])
    relative_sizes = np.array([getattr(obj, '_attributes', {}).get('relative_size', 0.0) for obj in all_objects])
    descriptions = np.array([getattr(obj, '_description', obj.class_name) for obj in all_objects])
    
    # Points (variable length, need to save as object array)
    points_3d_list = np.array([obj.points_3d for obj in all_objects], dtype=object)
    
    # Save to NPZ
    output_path = os.path.join(output_folder, "object_map.npz")
    np.savez(
        output_path,
        num_objects=len(all_objects),
        class_ids=class_ids,
        class_names=class_names,
        confidences=confidences,
        centers_3d=centers_3d,
        bboxes_2d=bboxes_2d,
        frame_indices=frame_indices,
        view_names=view_names,
        points_3d_list=points_3d_list,
        # Attributes
        colors=colors,
        sizes=sizes,
        materials=materials,
        relative_sizes=relative_sizes,
        descriptions=descriptions,
        allow_pickle=True
    )
    
    print(f"Saved {len(all_objects)} objects to {output_path}", color=FontColor.INFO)
    
    # Print statistics
    print("\n" + "=" * 60, color=FontColor.INFO)
    print("Object Mapping Statistics:", color=FontColor.INFO)
    print(f"  Total objects: {len(all_objects)}", color=FontColor.INFO)
    print(f"  Unique frames: {len(objects_by_frame)}", color=FontColor.INFO)
    print(f"  Average confidence: {confidences.mean():.3f}", color=FontColor.INFO)
    
    # Objects by class
    unique_classes, class_counts = np.unique(class_names, return_counts=True)
    print(f"  Objects by class:", color=FontColor.INFO)
    for cls, count in zip(unique_classes, class_counts):
        print(f"    {cls}: {count}", color=FontColor.INFO)
    
    # Objects by color
    unique_colors, color_counts = np.unique(colors[colors != 'unknown'], return_counts=True)
    if len(unique_colors) > 0:
        print(f"  Objects by color:", color=FontColor.INFO)
        for color, count in zip(unique_colors, color_counts):
            print(f"    {color}: {count}", color=FontColor.INFO)
    
    # Objects by size
    unique_sizes, size_counts = np.unique(sizes[sizes != 'unknown'], return_counts=True)
    if len(unique_sizes) > 0:
        print(f"  Objects by size:", color=FontColor.INFO)
        for size, count in zip(unique_sizes, size_counts):
            print(f"    {size}: {count}", color=FontColor.INFO)
    
    print("=" * 60 + "\n", color=FontColor.INFO)
    print(f"Object map saved to: {output_path}", color=FontColor.INFO)


def main():
    parser = argparse.ArgumentParser(description="Map objects to SLAM point cloud using YOLO-World")
    parser.add_argument("--slam_output", type=str, required=True,
                       help="Path to SLAM output folder (contains depths.npy, images.npy, etc.)")
    parser.add_argument("--output", type=str, default=None,
                       help="Output folder for object map (default: slam_output/objects_yolo_world)")
    parser.add_argument("--yolo_model_size", type=str, default="m",
                       choices=["n", "s", "m", "l", "x"],
                       help="YOLO-World model size: n(nano), s(small), m(medium), l(large), x(xlarge)")
    parser.add_argument("--conf_threshold", type=float, default=0.25,
                       help="YOLO-World confidence threshold")
    parser.add_argument("--custom_classes", type=str, nargs="+", default=None,
                       help="Custom classes for YOLO-World (e.g., 'black table' 'large chair')")
    parser.add_argument("--vis", action="store_true",
                       help="Show live visualization")
    parser.add_argument("--vis_save", action="store_true",
                       help="Save visualization recording")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda or cpu)")
    parser.add_argument("--no_attributes", action="store_true",
                       help="Skip attribute extraction (faster)")
    
    args = parser.parse_args()
    
    # Set output folder
    if args.output is None:
        args.output = os.path.join(args.slam_output, "objects_yolo_world")
    os.makedirs(args.output, exist_ok=True)
    
    # Load SLAM results
    slam_data = load_slam_results(args.slam_output)
    
    # Build SLAM point cloud
    world_points_all, point_colors_all, valid_masks_all = build_slam_pointcloud(slam_data, device=args.device)
    
    # Initialize YOLO-World Segmentation
    print("Initializing YOLO-World Segmentation...", color=FontColor.INFO)
    segmenter = create_yolo_world_segmentation(
        model_size=args.yolo_model_size,
        device=args.device,
        conf_threshold=args.conf_threshold
    )
    
    # Process each frame
    print("Processing frames and mapping objects to point cloud...", color=FontColor.INFO)
    objects_by_frame = {}
    
    for frame_idx in tqdm.tqdm(range(len(slam_data['images'])), desc="Mapping objects"):
        # Get frame data
        image = slam_data['images'][frame_idx]
        depth = slam_data['depths'][frame_idx]
        
        # Convert image to RGB uint8
        if image.min() < 0:
            image = (image + 1.0) / 2.0
            image = (image * 255).astype(np.uint8)
        else:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        
        # Ensure RGB format
        if len(image.shape) == 3:
            if image.shape[0] == 3 or image.shape[0] == 1:
                image = image.transpose(1, 2, 0)
            if image.shape[2] == 1:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Ensure image is at SLAM resolution (224x224) for proper alignment
        slam_resolution = (depth.shape[0], depth.shape[1])  # (H, W) = (224, 224)
        if image.shape[:2] != slam_resolution:
            # Resize to SLAM resolution before YOLO-World detection
            image = cv2.resize(image, (slam_resolution[1], slam_resolution[0]), interpolation=cv2.INTER_LINEAR)
        
        # Run YOLO-World detection on image at SLAM resolution
        objects_2d = segmenter.segment_with_attributes(
            image,
            extract_attributes=not args.no_attributes,
            custom_classes=args.custom_classes
        )
        
        if len(objects_2d) == 0:
            continue
        
        # Map objects to SLAM point cloud
        world_points_frame = world_points_all[frame_idx]
        point_colors_frame = point_colors_all[frame_idx]
        valid_mask_frame = valid_masks_all[frame_idx]
        
        mapped_objects = map_objects_to_pointcloud(
            objects_2d,
            world_points_frame,
            point_colors_frame,
            valid_mask_frame,
            frame_idx,
            image_shape=image.shape[:2]
        )
        
        if len(mapped_objects) > 0:
            objects_by_frame[frame_idx] = mapped_objects
            print(f"Frame {frame_idx}: Mapped {len(mapped_objects)} objects to point cloud", color=FontColor.INFO)
    
    # Save objects with attributes
    save_objects_with_attributes(objects_by_frame, args.output, slam_data)
    
    # Visualize if requested
    if args.vis or args.vis_save:
        print("Creating visualization...", color=FontColor.INFO)
        visualize_object_map(
            objects_by_frame,
            world_points_all,
            point_colors_all,
            valid_masks_all,
            output_path=os.path.join(args.output, "object_map_recording.rrd") if args.vis_save else None
        )
    
    print("Done!", color=FontColor.INFO)


if __name__ == "__main__":
    main()

