#!/usr/bin/env python3
"""
Run SLAM with object mapping using YOLO segmentation.
Creates a 3D object map showing objects in the SLAM map space.
"""

import torch
import numpy as np
from vista_slam.utils.slam_utils import FontColor, print_msg
from vista_slam.slam import OnlineSLAM
from vista_slam.object_mapper import ObjectMapper
import torch.backends.cudnn as cudnn
import rerun as rr
import cv2
import time
import argparse
import yaml
import munch
import os
import tqdm
from colorama import Fore
import random

print = print_msg


def log_object_map(objects, topic="world/objects"):
    """
    Log objects to Rerun for visualization.
    
    Args:
        objects: List of Object3D objects
        topic: Rerun topic path
    """
    if len(objects) == 0:
        return
    
    # Group objects by class for better visualization
    class_colors = {}
    random.seed(42)  # For consistent colors
    
    for obj in objects:
        if obj.class_name not in class_colors:
            # Generate a random color for this class
            color = [random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)]
            class_colors[obj.class_name] = color
    
    # Log each object
    for i, obj in enumerate(objects):
        obj_topic = f"{topic}/{obj.class_name}_{i}"
        
        # Log object center
        rr.log(
            obj_topic + "/center",
            rr.Points3D(
                positions=[obj.center_3d],
                colors=[class_colors[obj.class_name]],
                radii=0.05
            )
        )
        
        # Log object points (downsampled if too many)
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
                    radii=0.01
                )
            )


def process_frame_for_slam(frame, frame_name):
    """Process a frame directly for SLAM input"""
    import PIL.Image as Image
    pil_img = Image.fromarray(frame)
    
    # Convert to RGB
    rgb_pil = pil_img.convert('RGB')
    frame_rgb = np.array(rgb_pil, dtype=np.uint8)
    
    # Convert to tensor and normalize like the original pipeline
    frame_tensor = torch.from_numpy(frame_rgb.astype(np.float32)).permute(2, 0, 1) / 255.0
    frame_tensor = (frame_tensor - 0.5) / 0.5  # Normalize to [-1, 1]
    
    # Convert to grayscale using PIL
    gray_pil = rgb_pil.convert('L')
    frame_gray = np.array(gray_pil, dtype=np.uint8)
    
    return frame_tensor, frame_gray


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SLAM with object mapping")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config file (default: configs/default.yaml)")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, default=None, help="Output folder (overrides config)")
    parser.add_argument("--yolo_model", type=str, default="yolov8m-seg", help="YOLO model name")
    parser.add_argument("--vis", action="store_true", help="Enable Rerun visualization")
    parser.add_argument("--vis_save", action="store_true", help="Save Rerun recording")
    parser.add_argument("--max_frames", type=int, default=None, help="Maximum number of frames to process")
    parser.add_argument("--conf_threshold", type=float, default=0.25, help="YOLO confidence threshold")
    
    args = parser.parse_args()
    
    # Load config
    if not os.path.exists(args.config):
        print(f"Error: Config file not found: {args.config}", color=FontColor.WARNING)
        print(f"Available config files:", color=FontColor.INFO)
        config_dir = os.path.dirname(args.config) or "configs"
        if os.path.exists(config_dir):
            for f in os.listdir(config_dir):
                if f.endswith(('.yaml', '.yml')):
                    print(f"  - {os.path.join(config_dir, f)}", color=FontColor.INFO)
        raise FileNotFoundError(f"Config file not found: {args.config}")
    
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    
    if args.output is not None:
        cfg['output_dir'] = args.output
    if args.vis:
        cfg['rerun_vis'] = True
    if args.vis_save:
        cfg['rerun_save'] = True
    
    cfg['video_path'] = args.video
    cfg['keyframe_detection'] = 'flow'
    cfg['pgo_every'] = 50
    cfg = munch.Munch(cfg)
    
    # Use CUDA if available
    if cfg.device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available, falling back to CPU", color=FontColor.WARNING)
        cfg.device = "cpu"
    elif cfg.device != "cuda":
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    output_folder = cfg.output_dir
    os.makedirs(output_folder, exist_ok=True)
    
    # Initialize SLAM
    print("Initializing ViSTA-SLAM...", color=FontColor.INFO)
    slam = OnlineSLAM(
        ckpt_path=cfg.STA_pretrain_path,
        vocab_path=cfg.vocab_path,
        verbose=cfg.verbose,
        max_view_num=cfg.max_view_num,
        neighbor_edge_num=cfg.neighbor_edge_num,
        loop_edge_num=cfg.loop_edge_num,
        loop_dist_min=cfg.loop_dist_min,
        loop_nms=cfg.loop_nms,
        loop_cand_thresh_neighbor=cfg.loop_cand_thresh_neighbor,
        conf_thres=cfg.point_conf_thres,
        rel_pose_thres=cfg.rel_pose_thres,
        flow_thres=cfg.flow_thres,
        pgo_every=cfg.pgo_every,
        live_mode=True,
        device=cfg.device
    )
    
    # Initialize Object Mapper
    print("Initializing Object Mapper...", color=FontColor.INFO)
    object_mapper = ObjectMapper(
        yolo_model_name=args.yolo_model,
        device=cfg.device,
        conf_threshold=args.conf_threshold
    )
    
    # Initialize Rerun if visualization is enabled
    if cfg.rerun_vis or cfg.rerun_save:
        rr.init("SLAM with Object Mapping", spawn=False)
        if cfg.rerun_save:
            rrd_path = os.path.join(output_folder, "object_map_recording.rrd")
            rr.save(rrd_path)
            print(f"Saving Rerun recording to: {rrd_path}", color=FontColor.INFO)
        if cfg.rerun_vis:
            rr.connect_grpc(cfg.rerun_url)
        rr.log(f"/world", rr.Transform3D())
        rr.log(f"/world/objects", rr.Transform3D())
    
    # Open video
    cap = cv2.VideoCapture(cfg.video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {cfg.video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video opened: {total_frames} frames at {fps} FPS, {width}x{height}", color=FontColor.INFO)
    
    max_frames = cfg.max_view_num if args.max_frames is None else min(cfg.max_view_num, args.max_frames)
    if max_frames > total_frames:
        max_frames = total_frames
    
    print(f"Processing up to {max_frames} frames", color=FontColor.INFO)
    
    first = True
    is_optimized = False
    t = 0
    
    pbar = tqdm.tqdm(total=max_frames, position=0,
                     bar_format=Fore.GREEN+"[Progress] "+Fore.RESET+"{percentage:3.0f}%|{bar}| [{n_fmt}/{total_fmt} frames]")
    
    while t < max_frames:
        pbar.n = int(t+1)
        pbar.refresh()
        
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"Failed to read frame {t}, ending video processing", color=FontColor.WARNING)
            break
        
        frame = np.asarray(frame, dtype=np.uint8)
        
        # Process frame for SLAM
        img_tensor, img_gray = process_frame_for_slam(frame, f"{t:06d}")
        
        # Check if this is a keyframe
        is_keyframe = slam.flow_tracker.compute_disparity(img_gray, visualize=False)
        
        if not is_keyframe:
            if t == max_frames - 1 and not is_optimized:
                print("Running final pose graph optimization...", color=FontColor.INFO)
                slam.pose_graph_optimize()
                torch.cuda.empty_cache()
            t += 1
            continue
        
        # Prepare input for SLAM
        img_shape = torch.tensor([height, width]).unsqueeze(0)
        img = img_tensor.unsqueeze(0).to(slam.device)
        
        input_value = {'rgb': img, 'shape': img_shape, 'gray': img_gray, 'view_name': f"{t:06d}.png"}
        
        # Run SLAM step
        is_optimized = slam.step(input_value, force_pgo=(t == max_frames - 1))
        
        if first:
            first = False
            t += 1
            continue
        
        if slam.view_num > cfg.max_view_num:
            print(f"Max view number {cfg.max_view_num} reached, stopping", color=FontColor.WARNING)
            slam.pose_graph_optimize()
            is_optimized = True
            torch.cuda.empty_cache()
            break
        
        # Process objects for the latest view (after SLAM has processed it)
        if slam.view_num >= 2 and is_optimized:
            view_idx = slam.view_num - 1  # Latest view
            
            try:
                # Get view data from SLAM
                view_data = slam.get_view(view_idx, filter_outlier=True)
                
                pose = view_data.pose.numpy()  # (4, 4) world-to-camera
                depth = view_data.depth.numpy()  # (H, W)
                intrinsics = view_data.intri.numpy()  # (3, 3)
                
                # Get scale
                best_node = slam.pose_graph_nodes.view_to_best_node[view_idx][0]
                Sim3 = slam.pose_graph_nodes.poses[best_node]
                scale = Sim3.scale().cpu().item()
                
                # Get original image
                if view_idx < len(slam.imgs):
                    image = slam.imgs[view_idx]
                    
                    # Convert image to RGB uint8 format
                    if isinstance(image, torch.Tensor):
                        image = image.cpu().numpy()
                    
                    # Handle different image formats
                    if image.min() < 0:  # Normalized to [-1, 1]
                        image = (image + 1.0) / 2.0
                        image = (image * 255).astype(np.uint8)
                    else:
                        image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
                    
                    # Ensure shape is (H, W, 3)
                    if len(image.shape) == 3:
                        if image.shape[0] == 3 or image.shape[0] == 1:  # CHW format
                            image = image.transpose(1, 2, 0)
                        if image.shape[2] == 1:  # Grayscale
                            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                    else:  # Grayscale 2D
                        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                    
                    # Resize image to match depth if needed
                    if image.shape[:2] != depth.shape[:2]:
                        image = cv2.resize(image, (depth.shape[1], depth.shape[0]))
                    
                    # Process frame with object mapper
                    objects = object_mapper.process_frame(
                        image=image,
                        depth=depth,
                        pose=pose,
                        intrinsics=intrinsics,
                        frame_idx=view_idx,
                        view_name=slam.view_names[view_idx] if view_idx < len(slam.view_names) else f"frame_{view_idx:06d}",
                        scale=scale
                    )
                    
                    if len(objects) > 0:
                        print(f"View {view_idx}: Detected {len(objects)} objects", color=FontColor.INFO)
                    
                    # Log to Rerun if enabled
                    if (cfg.rerun_vis or cfg.rerun_save) and len(objects) > 0:
                        rr.set_time("index", sequence=t)
                        log_object_map(objects)
            except Exception as e:
                print(f"Warning: Could not process objects for view {view_idx}: {e}", color=FontColor.WARNING)
        
        t += 1
    
    pbar.close()
    cap.release()
    
    print(f"Total keyframes detected: {slam.view_num}", color=FontColor.INFO)
    
    # Process all remaining views for objects (in case some were missed)
    print("Processing remaining views for object mapping...", color=FontColor.INFO)
    for view_idx in tqdm.tqdm(range(slam.view_num), desc="Mapping objects"):
        try:
            view_data = slam.get_view(view_idx, filter_outlier=True)
            
            pose = view_data.pose.numpy()
            depth = view_data.depth.numpy()
            intrinsics = view_data.intri.numpy()
            
            best_node = slam.pose_graph_nodes.view_to_best_node[view_idx][0]
            Sim3 = slam.pose_graph_nodes.poses[best_node]
            scale = Sim3.scale().cpu().item()
            
            if view_idx < len(slam.imgs):
                image = slam.imgs[view_idx]
                
                if isinstance(image, torch.Tensor):
                    image = image.cpu().numpy()
                
                if image.min() < 0:
                    image = (image + 1.0) / 2.0
                    image = (image * 255).astype(np.uint8)
                else:
                    image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
                
                if len(image.shape) == 3:
                    if image.shape[0] == 3 or image.shape[0] == 1:
                        image = image.transpose(1, 2, 0)
                    if image.shape[2] == 1:
                        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                else:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                
                if image.shape[:2] != depth.shape[:2]:
                    image = cv2.resize(image, (depth.shape[1], depth.shape[0]))
                
                # Check if already processed
                if view_idx not in object_mapper.objects_by_frame:
                    objects = object_mapper.process_frame(
                        image=image,
                        depth=depth,
                        pose=pose,
                        intrinsics=intrinsics,
                        frame_idx=view_idx,
                        view_name=slam.view_names[view_idx] if view_idx < len(slam.view_names) else f"frame_{view_idx:06d}",
                        scale=scale
                    )
                    
                    if len(objects) > 0 and (cfg.rerun_vis or cfg.rerun_save):
                        log_object_map(objects)
        except Exception as e:
            print(f"Warning: Could not process objects for view {view_idx}: {e}", color=FontColor.WARNING)
    
    # Save SLAM data
    print(f"Saving results to {output_folder}...", color=FontColor.INFO)
    slam.save_data_all(
        output_folder,
        save_view_graph=True,
        save_poses=True,
        save_images=True,
        save_scales=True,
        save_depths=True,
        save_intrinsics=True,
        save_confs=True,
        save_ply=True
    )
    
    # Save object map
    object_map_path = os.path.join(output_folder, "object_map.npz")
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
    
    if cfg.rerun_save:
        rrd_path = os.path.join(output_folder, "object_map_recording.rrd")
        if os.path.exists(rrd_path):
            file_size = os.path.getsize(rrd_path) / (1024 * 1024)
            print(f"\nRerun recording saved: {rrd_path} ({file_size:.2f} MB)", color=FontColor.INFO)
    
    print(f"\nObject map saved to: {object_map_path}", color=FontColor.INFO)
    print("Done!", color=FontColor.INFO)
