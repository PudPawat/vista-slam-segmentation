#!/usr/bin/env python3
"""
Map objects to SLAM point cloud.
This script takes SLAM output and maps YOLO-detected objects to the 3D point cloud.
Runs as a separate process after SLAM is complete.
"""

import torch
import numpy as np
from vista_slam.utils.slam_utils import FontColor, print_msg, compute_local_pointclouds
from vista_slam.object_mapper import ObjectMapper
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
    # poses are world-to-camera, transpose gives camera-to-world
    world_points_hom = torch.bmm(points_hom.float(), poses_t.transpose(1, 2).float())  # (N, H*W, 4)
    world_points = world_points_hom[..., :3].view(N, H, W, 3)
    
    # Get colors from images
    if images.min() < 0:  # Normalized to [-1, 1]
        images_normalized = (images + 1.0) / 2.0
    else:
        images_normalized = images if images.max() <= 1.0 else images / 255.0
    
    # Ensure images are in (N, H, W, 3) format
    if len(images_normalized.shape) == 4:
        if images_normalized.shape[1] == 3 or images_normalized.shape[1] == 1:  # (N, C, H, W)
            images_normalized = images_normalized.transpose(0, 2, 3, 1)  # (N, H, W, C)
        if images_normalized.shape[3] == 1:  # Grayscale
            images_normalized = np.repeat(images_normalized, 3, axis=3)
    else:
        # Handle 2D grayscale
        images_normalized = np.stack([images_normalized] * 3, axis=-1)
    
    # Resize images to match depth if needed
    if images_normalized.shape[1:3] != (H, W):
        images_resized = []
        for img in images_normalized:
            img_resized = cv2.resize(img, (W, H))
            images_resized.append(img_resized)
        images_normalized = np.array(images_resized)
    
    point_colors = images_normalized
    
    return world_points.cpu().numpy(), point_colors, masks


def map_objects_to_pointcloud(objects, world_points, point_colors, valid_masks, frame_idx, image_shape=None):
    """
    Map 2D object detections to 3D point cloud for a specific frame.
    Uses the exact same point cloud that SLAM generates.
    
    Args:
        objects: List of Object3D objects detected in this frame
        world_points: (H, W, 3) point cloud in world coordinates for this frame (from SLAM)
        point_colors: (H, W, 3) RGB colors for this frame
        valid_masks: (H, W) boolean mask for valid points (from SLAM confidence)
        frame_idx: Frame index
        image_shape: Original image shape (H, W) for mask resizing
    
    Returns:
        List of Object3D objects with updated 3D points from SLAM point cloud
    """
    mapped_objects = []
    
    for obj in objects:
        # Get 2D mask from YOLO
        mask_2d = obj.mask_2d
        
        # YOLO mask should already be at SLAM resolution (224x224) since we resized image before YOLO
        # But verify and resize if needed (for safety)
        if mask_2d.shape != world_points.shape[:2]:
            # Resize YOLO mask to match SLAM point cloud resolution exactly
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
        
        # Combine YOLO mask with SLAM's valid mask (confidence threshold)
        # This ensures we only use points that SLAM considers valid
        combined_mask = mask_2d_resized & valid_masks
        
        # Get 3D points from SLAM's point cloud (exact same points SLAM uses)
        object_points_3d = world_points[combined_mask]
        
        if len(object_points_3d) < 10:  # Minimum points
            continue
        
        # Update object with SLAM point cloud points
        obj.points_3d = object_points_3d
        # Use median for robustness (less sensitive to outliers than mean)
        obj.center_3d = np.median(object_points_3d, axis=0)
        
        mapped_objects.append(obj)
    
    return mapped_objects


def associate_objects_across_frames(objects_frame1, objects_frame2, distance_threshold=0.5, class_match=True):
    """
    Associate objects between two frames based on 3D spatial distance and class.
    
    Args:
        objects_frame1: List of Object3D from frame 1
        objects_frame2: List of Object3D from frame 2
        distance_threshold: Maximum 3D distance for association (meters)
        class_match: Whether objects must have same class to be associated
    
    Returns:
        List of (idx1, idx2, distance) tuples representing associations
    """
    associations = []
    
    for i, obj1 in enumerate(objects_frame1):
        for j, obj2 in enumerate(objects_frame2):
            # Check class match if required
            if class_match and obj1.class_name != obj2.class_name:
                continue
            
            # Compute 3D distance
            distance = np.linalg.norm(obj1.center_3d - obj2.center_3d)
            
            if distance < distance_threshold:
                associations.append((i, j, distance))
    
    # Sort by distance and use greedy matching
    associations.sort(key=lambda x: x[2])
    matched_frame1 = set()
    matched_frame2 = set()
    final_associations = []
    
    for i, j, dist in associations:
        if i not in matched_frame1 and j not in matched_frame2:
            final_associations.append((i, j, dist))
            matched_frame1.add(i)
            matched_frame2.add(j)
    
    return final_associations


def smooth_object_trajectory(track_objects, alpha=0.7, use_velocity=True):
    """
    Smooth object trajectory using exponential moving average.
    
    Args:
        track_objects: List of Object3D objects in a track (sorted by frame_idx)
        alpha: Smoothing factor (0-1), higher = more smoothing
    
    Returns:
        List of Object3D objects with smoothed centers
    """
    if len(track_objects) <= 1:
        return track_objects
    
    # Sort by frame index
    sorted_objs = sorted(track_objects, key=lambda x: x.frame_idx)
    
    # Smooth centers using exponential moving average with velocity prediction
    smoothed_centers = [sorted_objs[0].center_3d.copy()]
    velocities = [np.zeros(3)]  # Velocity in 3D space
    
    for i in range(1, len(sorted_objs)):
        prev_smooth = smoothed_centers[-1]
        curr_raw = sorted_objs[i].center_3d
        prev_vel = velocities[-1]
        
        # Calculate frame difference (assuming frames are sequential)
        frame_diff = sorted_objs[i].frame_idx - sorted_objs[i-1].frame_idx
        if frame_diff == 0:
            frame_diff = 1
        
        # Predict position using velocity
        if use_velocity and i > 1:
            predicted = prev_smooth + prev_vel * frame_diff
            # Blend between prediction and observation (more weight on prediction for smoothness)
            curr_raw = 0.5 * predicted + 0.5 * curr_raw
        
        # Exponential moving average with adaptive alpha based on frame gap
        # Closer frames get more smoothing
        adaptive_alpha = alpha
        if frame_diff == 1:
            adaptive_alpha = min(0.95, alpha + 0.1)  # More smoothing for consecutive frames
        elif frame_diff > 5:
            adaptive_alpha = max(0.5, alpha - 0.1)  # Less smoothing for far frames
        
        smoothed = adaptive_alpha * prev_smooth + (1 - adaptive_alpha) * curr_raw
        smoothed_centers.append(smoothed)
        
        # Update velocity estimate
        vel = (smoothed - prev_smooth) / frame_diff
        velocities.append(vel)
    
    # Update object centers
    for i, obj in enumerate(sorted_objs):
        obj.center_3d = smoothed_centers[i]
    
    return sorted_objs


def optimize_object_map(objects_by_frame, frame_start, frame_end, distance_threshold=0.5, smooth_trajectories=True, smooth_alpha=0.7):
    """
    Optimize object map by merging duplicate detections across frames.
    Similar to SLAM's pose graph optimization but for objects.
    
    Args:
        objects_by_frame: Dict mapping frame_idx to list of objects
        frame_start: Start frame index for optimization window
        frame_end: End frame index for optimization window
        distance_threshold: Maximum distance for merging objects (meters)
    
    Returns:
        Updated objects_by_frame with merged objects
    """
    print(f"Optimizing object map for frames {frame_start} to {frame_end}...", color=FontColor.INFO)
    
    # Track objects across frames in this window
    object_tracks = {}  # track_id -> list of (frame_idx, obj_idx) pairs
    next_track_id = 0
    used_objects = set()  # Track which objects have been used
    
    # Process frames in order
    for frame_idx in range(frame_start, frame_end):
        if frame_idx not in objects_by_frame:
            continue
        
        current_objects = objects_by_frame[frame_idx]
        
        # Try to associate with existing tracks
        for track_id, track in object_tracks.items():
            if len(track) == 0:
                continue
            
            # Get last object in track
            last_frame_idx, last_obj_idx = track[-1]
            if last_frame_idx not in objects_by_frame:
                continue
            if last_obj_idx >= len(objects_by_frame[last_frame_idx]):
                continue
            
            last_obj = objects_by_frame[last_frame_idx][last_obj_idx]
            
            # Find best match in current frame
            # Use adaptive distance threshold: larger for nearby frames, smaller for far frames
            frame_gap = frame_idx - last_frame_idx
            if frame_gap <= 5:
                # Very close frames: allow larger distance (object might move slightly)
                adaptive_threshold = distance_threshold * 2.0
            elif frame_gap <= 20:
                # Medium gap: use normal threshold
                adaptive_threshold = distance_threshold * 1.5
            else:
                # Large gap: use stricter threshold
                adaptive_threshold = distance_threshold
            
            best_match = None
            best_distance = float('inf')
            
            for i, curr_obj in enumerate(current_objects):
                if (frame_idx, i) in used_objects:
                    continue
                if curr_obj.class_name != last_obj.class_name:
                    continue
                
                distance = np.linalg.norm(curr_obj.center_3d - last_obj.center_3d)
                if distance < adaptive_threshold and distance < best_distance:
                    best_match = i
                    best_distance = distance
            
            if best_match is not None:
                track.append((frame_idx, best_match))
                used_objects.add((frame_idx, best_match))
                continue
        
        # Create new tracks for unassociated objects
        for i, obj in enumerate(current_objects):
            if (frame_idx, i) in used_objects:
                continue
            
            object_tracks[next_track_id] = [(frame_idx, i)]
            used_objects.add((frame_idx, i))
            next_track_id += 1
    
    # First, merge duplicate objects in the same frame (intra-frame merging)
    # This handles cases where the same object is detected multiple times in one frame
    for frame_idx in range(frame_start, frame_end):
        if frame_idx not in objects_by_frame:
            continue
        
        frame_objects = objects_by_frame[frame_idx]
        if len(frame_objects) <= 1:
            continue
        
        # Group objects by class
        merged_frame_objects = []
        used_in_frame = set()
        
        for i, obj1 in enumerate(frame_objects):
            if i in used_in_frame:
                continue
            
            # Find similar objects in same frame
            similar_objects = [obj1]
            for j, obj2 in enumerate(frame_objects[i+1:], start=i+1):
                if j in used_in_frame:
                    continue
                if obj1.class_name != obj2.class_name:
                    continue
                
                distance = np.linalg.norm(obj1.center_3d - obj2.center_3d)
                if distance < distance_threshold * 0.5:  # Stricter for same frame
                    similar_objects.append(obj2)
                    used_in_frame.add(j)
            
            if len(similar_objects) > 1:
                # Merge similar objects in same frame
                centers = np.array([obj.center_3d for obj in similar_objects])
                confidences = np.array([obj.confidence for obj in similar_objects])
                all_points = np.concatenate([obj.points_3d for obj in similar_objects], axis=0)
                
                if confidences.sum() > 0:
                    weights = confidences / confidences.sum()
                    merged_center = np.average(centers, axis=0, weights=weights)
                else:
                    merged_center = np.mean(centers, axis=0)
                
                best_obj = similar_objects[np.argmax(confidences)]
                from vista_slam.object_mapper import Object3D
                merged_obj = Object3D(
                    class_id=best_obj.class_id,
                    class_name=best_obj.class_name,
                    confidence=np.max(confidences),
                    center_3d=merged_center,
                    bbox_2d=best_obj.bbox_2d,
                    mask_2d=None,
                    points_3d=all_points,
                    frame_idx=frame_idx,
                    view_name=f"merged_frame_{frame_idx}"
                )
                merged_frame_objects.append(merged_obj)
                used_in_frame.add(i)
            else:
                merged_frame_objects.append(obj1)
                used_in_frame.add(i)
        
        objects_by_frame[frame_idx] = merged_frame_objects
    
    # Merge objects in each track
    merged_by_frame = {}
    total_before = sum(len(objs) for frame_idx, objs in objects_by_frame.items() 
                      if frame_start <= frame_idx < frame_end)
    
    for track_id, track in object_tracks.items():
        if len(track) == 0:
            continue
        
        # Get all objects in this track
        track_objects = []
        for frame_idx, obj_idx in track:
            if frame_idx in objects_by_frame and obj_idx < len(objects_by_frame[frame_idx]):
                track_objects.append(objects_by_frame[frame_idx][obj_idx])
        
        if len(track_objects) == 0:
            continue
        
        # Merge: use weighted average of centers, combine points, use highest confidence
        centers = np.array([obj.center_3d for obj in track_objects])
        confidences = np.array([obj.confidence for obj in track_objects])
        
        # Weighted average center (by confidence)
        if confidences.sum() > 0:
            weights = confidences / confidences.sum()
            merged_center = np.average(centers, axis=0, weights=weights)
        else:
            merged_center = np.mean(centers, axis=0)
        
        # Combine all points
        all_points = np.concatenate([obj.points_3d for obj in track_objects], axis=0)
        
        # Use best object as template
        best_obj_idx = np.argmax(confidences)
        best_obj = track_objects[best_obj_idx]
        
        # Smooth trajectory if multiple detections
        if smooth_trajectories and len(track_objects) > 1:
            track_objects = smooth_object_trajectory(track_objects, alpha=smooth_alpha, use_velocity=True)
        
        # Create one merged object per frame in track (for smooth visualization)
        # But use smoothed centers
        for i, (frame_idx, obj_idx) in enumerate(track):
            if frame_idx not in merged_by_frame:
                merged_by_frame[frame_idx] = []
            
            # Use smoothed center for this frame
            if i < len(track_objects):
                obj = track_objects[i]
                # Update points to include all points from track (for better visualization)
                from vista_slam.object_mapper import Object3D
                merged_obj = Object3D(
                    class_id=obj.class_id,
                    class_name=obj.class_name,
                    confidence=obj.confidence,
                    center_3d=obj.center_3d,  # Use smoothed center
                    bbox_2d=obj.bbox_2d,
                    mask_2d=None,
                    points_3d=obj.points_3d,  # Keep original points for this frame
                    frame_idx=frame_idx,
                    view_name=f"track_{track_id}_frame_{frame_idx}"
                )
                merged_by_frame[frame_idx].append(merged_obj)
    
    # Add objects not in optimization window (keep as-is)
    for frame_idx, objects in objects_by_frame.items():
        if frame_idx < frame_start or frame_idx >= frame_end:
            if frame_idx not in merged_by_frame:
                merged_by_frame[frame_idx] = []
            # Only add objects that weren't in the optimization window
            merged_by_frame[frame_idx].extend(objects)
    
    total_after = sum(len(objs) for frame_idx, objs in merged_by_frame.items() 
                     if frame_start <= frame_idx < frame_end)
    print(f"  Merged {total_before} objects into {total_after} tracks", color=FontColor.INFO)
    
    return merged_by_frame


def visualize_object_map(objects, world_points_all, point_colors_all, valid_masks_all, output_path=None):
    """
    Visualize object map in Rerun.
    
    Args:
        objects: List of all Object3D objects
        world_points_all: (N, H, W, 3) all point clouds
        point_colors_all: (N, H, W, 3) all colors
        valid_masks_all: (N, H, W) all valid masks
        output_path: Optional path to save Rerun recording
    """
    if output_path:
        rr.init("Object Map in SLAM Point Cloud", spawn=False)
        rr.save(output_path)
        print(f"Saving visualization to {output_path}...", color=FontColor.INFO)
    else:
        rr.init("Object Map in SLAM Point Cloud", spawn=True)
    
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
    
    # Log objects
    import random
    random.seed(42)
    class_colors = {}
    
    for obj in objects:
        if obj.class_name not in class_colors:
            color = [random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)]
            class_colors[obj.class_name] = color
    
    for i, obj in enumerate(objects):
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
            colors = np.array([class_colors[obj.class_name]] * len(points))
            rr.log(
                obj_topic + "/points",
                rr.Points3D(
                    positions=points,
                    colors=colors,
                    radii=0.02
                )
            )
    
    print("Visualization ready. Close Rerun window or press Ctrl+C to exit.", color=FontColor.INFO)
    if output_path:
        print(f"Recording saved to {output_path}", color=FontColor.INFO)


def main():
    parser = argparse.ArgumentParser(description="Map objects to SLAM point cloud")
    parser.add_argument("--slam_output", type=str, required=True,
                       help="Path to SLAM output folder (contains depths.npy, images.npy, etc.)")
    parser.add_argument("--output", type=str, default=None,
                       help="Output folder for object map (default: slam_output/objects)")
    parser.add_argument("--yolo_model", type=str, default="yolov8m-seg",
                       help="YOLO model name")
    parser.add_argument("--conf_threshold", type=float, default=0.25,
                       help="YOLO confidence threshold")
    parser.add_argument("--vis", action="store_true",
                       help="Show live visualization")
    parser.add_argument("--vis_save", action="store_true",
                       help="Save visualization recording")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda or cpu)")
    parser.add_argument("--optimize_every", type=int, default=50,
                       help="Optimize object map every N frames (default: 50)")
    parser.add_argument("--merge_distance", type=float, default=0.5,
                       help="Maximum distance for merging objects across frames (meters, default: 0.5)")
    parser.add_argument("--smooth_alpha", type=float, default=0.85,
                       help="Smoothing factor for object trajectories (0-1, default: 0.85, higher=more smoothing)")
    
    args = parser.parse_args()
    
    # Set output folder
    if args.output is None:
        args.output = os.path.join(args.slam_output, "objects")
    os.makedirs(args.output, exist_ok=True)
    
    # Load SLAM results
    slam_data = load_slam_results(args.slam_output)
    
    # Build SLAM point cloud
    world_points_all, point_colors_all, valid_masks_all = build_slam_pointcloud(slam_data, device=args.device)
    
    # Initialize Object Mapper
    print("Initializing Object Mapper...", color=FontColor.INFO)
    object_mapper = ObjectMapper(
        yolo_model_name=args.yolo_model,
        device=args.device,
        conf_threshold=args.conf_threshold
    )
    
    # Process each frame
    print("Processing frames and mapping objects to point cloud...", color=FontColor.INFO)
    all_mapped_objects = []
    objects_by_frame = {}
    
    for frame_idx in tqdm.tqdm(range(len(slam_data['images'])), desc="Mapping objects"):
        # Get frame data
        image = slam_data['images'][frame_idx]
        depth = slam_data['depths'][frame_idx]
        pose = slam_data['poses'][frame_idx]
        scale = slam_data['scales'][frame_idx]
        
        if slam_data['intrinsics'].ndim == 2:
            intrinsics = slam_data['intrinsics']
        else:
            intrinsics = slam_data['intrinsics'][frame_idx] if slam_data['intrinsics'].shape[0] > frame_idx else slam_data['intrinsics'][0]
        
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
        # SLAM processes images at 224x224, so YOLO should run at same resolution
        slam_resolution = (depth.shape[0], depth.shape[1])  # (H, W) = (224, 224)
        if image.shape[:2] != slam_resolution:
            # Resize to SLAM resolution before YOLO detection
            # This ensures masks align perfectly with SLAM point cloud
            image = cv2.resize(image, (slam_resolution[1], slam_resolution[0]), interpolation=cv2.INTER_LINEAR)
        
        # Run YOLO detection on image at SLAM resolution
        seg_result = object_mapper.yolo.segment_image(image)
        
        if seg_result['masks'] is None or len(seg_result['masks']) == 0:
            continue
        
        # Create Object3D objects from YOLO results
        from vista_slam.object_mapper import Object3D
        
        objects_2d = []
        masks = seg_result['masks']
        boxes = seg_result['boxes']
        scores = seg_result['scores']
        class_ids = seg_result['class_ids']
        class_names = seg_result['class_names']
        
        for i in range(len(masks)):
            obj = Object3D(
                class_id=int(class_ids[i]),
                class_name=class_names[i] if class_names else f"class_{int(class_ids[i])}",
                confidence=float(scores[i]),
                center_3d=np.array([0, 0, 0]),  # Will be updated
                bbox_2d=boxes[i] if boxes is not None else np.array([0, 0, 0, 0]),
                mask_2d=masks[i],
                points_3d=np.array([]),  # Will be updated
                frame_idx=frame_idx,
                view_name=f"frame_{frame_idx:06d}"
            )
            objects_2d.append(obj)
        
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
        
        objects_by_frame[frame_idx] = mapped_objects
        all_mapped_objects.extend(mapped_objects)
        
        if len(mapped_objects) > 0:
            print(f"Frame {frame_idx}: Mapped {len(mapped_objects)} objects to point cloud", color=FontColor.INFO)
        
        # Optimize object map every N frames
        if (frame_idx + 1) % args.optimize_every == 0:
            frame_start = max(0, frame_idx + 1 - args.optimize_every)
            frame_end = frame_idx + 1
            
            objects_by_frame = optimize_object_map(
                objects_by_frame,
                frame_start,
                frame_end,
                distance_threshold=args.merge_distance,
                smooth_trajectories=True,
                smooth_alpha=args.smooth_alpha
            )
            
            # Update all_mapped_objects from objects_by_frame
            all_mapped_objects = []
            for objs in objects_by_frame.values():
                all_mapped_objects.extend(objs)
    
    # Final optimization for remaining frames
    if len(objects_by_frame) > 0:
        remaining_start = (len(slam_data['images']) // args.optimize_every) * args.optimize_every
        if remaining_start < len(slam_data['images']):
            print("Running final optimization...", color=FontColor.INFO)
            objects_by_frame = optimize_object_map(
                objects_by_frame,
                remaining_start,
                len(slam_data['images']),
                distance_threshold=args.merge_distance,
                smooth_trajectories=True,
                smooth_alpha=args.smooth_alpha
            )
            
            # Update all_mapped_objects from objects_by_frame
            all_mapped_objects = []
            for objs in objects_by_frame.values():
                all_mapped_objects.extend(objs)
    
    # Store in object mapper for saving
    object_mapper.objects_3d = all_mapped_objects
    object_mapper.objects_by_frame = objects_by_frame
    
    # Save object map
    object_map_path = os.path.join(args.output, "object_map.npz")
    object_mapper.save_objects(object_map_path)
    
    # Print statistics
    stats = object_mapper.get_statistics()
    print("\n" + "=" * 60, color=FontColor.INFO)
    print("Object Mapping Statistics:", color=FontColor.INFO)
    print(f"  Total objects: {stats['total_objects']}", color=FontColor.INFO)
    print(f"  Unique frames: {stats['unique_frames']}", color=FontColor.INFO)
    if stats['total_objects'] > 0:
        print(f"  Average confidence: {stats['avg_confidence']:.3f}", color=FontColor.INFO)
        print("  Objects by class:", color=FontColor.INFO)
        for class_name, count in stats['class_counts'].items():
            print(f"    {class_name}: {count}", color=FontColor.INFO)
    print("=" * 60, color=FontColor.INFO)
    
    # Visualize
    if args.vis or args.vis_save:
        vis_path = os.path.join(args.output, "object_map_recording.rrd") if args.vis_save else None
        visualize_object_map(
            all_mapped_objects,
            world_points_all,
            point_colors_all,
            valid_masks_all,
            output_path=vis_path
        )
    
    print(f"\nObject map saved to: {object_map_path}", color=FontColor.INFO)
    print("Done!", color=FontColor.INFO)


if __name__ == "__main__":
    main()

