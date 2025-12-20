#!/usr/bin/env python3
"""
Batch process videos to create object maps.
Processes all videos in a dataset folder and generates object map .txt files.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
from vista_slam.utils.slam_utils import FontColor, print_msg
import time

print = print_msg


def find_video_files(dataset_path, filter_json_path=None):
    """
    Find all video files in the dataset folder.
    
    Args:
        dataset_path: Path to folder containing videos
        filter_json_path: Optional path to JSON file with scene_ids to filter by
    
    Returns:
        List of video file paths
    """
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv']
    video_files = []
    
    # Load scene IDs from JSON if provided
    allowed_scene_ids = None
    if filter_json_path and os.path.exists(filter_json_path):
        import json
        print(f"Loading scene IDs from {filter_json_path}...", color=FontColor.INFO)
        try:
            with open(filter_json_path, 'r') as f:
                data = json.load(f)
            
            # Extract scene_ids from questions
            questions = data.get('questions', [])
            allowed_scene_ids = set()
            for q in questions:
                scene_id = q.get('scene_id')
                if scene_id:
                    allowed_scene_ids.add(scene_id)
            
            print(f"Found {len(allowed_scene_ids)} unique scene IDs in JSON", color=FontColor.INFO)
        except Exception as e:
            print(f"Warning: Could not load filter JSON: {e}", color=FontColor.WARNING)
            allowed_scene_ids = None
    
    # Find all video files
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if any(file.lower().endswith(ext) for ext in video_extensions):
                video_path = os.path.join(root, file)
                
                # Filter by scene_id if JSON provided
                if allowed_scene_ids is not None:
                    # Extract scene_id from filename (e.g., "scene0050_00.mp4" -> "scene0050_00")
                    video_name = Path(file).stem  # Remove extension
                    # Match scene_id exactly or as prefix (e.g., "scene0050_00" matches "scene0050_00" or "scene0050_00_extra")
                    matched = False
                    for scene_id in allowed_scene_ids:
                        # Exact match or video name starts with scene_id followed by underscore/dot/end
                        if video_name == scene_id or video_name.startswith(scene_id + '_') or video_name.startswith(scene_id + '.'):
                            matched = True
                            break
                    
                    if not matched:
                        continue  # Skip this video
                
                video_files.append(video_path)
    
    return sorted(video_files)


def process_single_video(video_path, output_base, config_path, 
                         yolo_model_size="m", conf_threshold=0.25,
                         distance_threshold=1.0, skip_slam=False):
    """
    Process a single video: SLAM -> Object Mapping -> Virtual Map -> .txt
    
    Args:
        video_path: Path to input video
        output_base: Base output directory
        config_path: SLAM config file path
        yolo_model_size: YOLO-World model size
        conf_threshold: YOLO confidence threshold
        distance_threshold: Distance threshold for grouping objects
        skip_slam: Skip SLAM if results already exist
    
    Returns:
        (success, output_txt_path) tuple
    """
    video_name = Path(video_path).stem
    video_dir = Path(video_path).parent.name
    
    # Create output structure: output_base/video_dir/video_name/
    if video_dir and video_dir != "video":
        output_folder = os.path.join(output_base, video_dir, video_name)
    else:
        output_folder = os.path.join(output_base, video_name)
    
    os.makedirs(output_folder, exist_ok=True)
    
    slam_output = os.path.join(output_folder, "slam_results")
    objects_output = os.path.join(slam_output, "objects_yolo_world")
    txt_output = os.path.join(objects_output, "virtual_object_list.txt")
    
    print(f"\n{'='*80}", color=FontColor.INFO)
    print(f"Processing: {video_path}", color=FontColor.INFO)
    print(f"Output: {output_folder}", color=FontColor.INFO)
    print(f"{'='*80}", color=FontColor.INFO)
    
    # Step 1: Run SLAM
    # Run SLAM if: (not skipping SLAM) OR (skipping but file doesn't exist)
    if not (skip_slam and os.path.exists(os.path.join(slam_output, "depths.npy"))):
        print(f"\n[Step 1/3] Running SLAM...", color=FontColor.INFO)
        try:
            cmd = [
                sys.executable, "run_video_simple.py",
                "--config", config_path,
                "--video", video_path,
                "--output", slam_output
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            if result.returncode != 0:
                print(f"SLAM failed: {result.stderr}", color=FontColor.WARNING)
                return False, None
        except subprocess.TimeoutExpired:
            print(f"SLAM timed out for {video_path}", color=FontColor.WARNING)
            return False, None
        except Exception as e:
            print(f"SLAM error: {e}", color=FontColor.WARNING)
            return False, None
    else:
        print(f"\n[Step 1/3] SLAM results already exist, skipping...", color=FontColor.INFO)
    
    # Step 2: Map objects with YOLO-World
    if not os.path.exists(os.path.join(objects_output, "object_map.npz")):
        print(f"\n[Step 2/3] Mapping objects with YOLO-World...", color=FontColor.INFO)
        try:
            cmd = [
                sys.executable, "map_objects_to_slam_yolo_world.py",
                "--slam_output", slam_output,
                "--output", objects_output,
                "--yolo_model_size", yolo_model_size,
                "--conf_threshold", str(conf_threshold)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            if result.returncode != 0:
                print(f"Object mapping failed: {result.stderr}", color=FontColor.WARNING)
                return False, None
        except subprocess.TimeoutExpired:
            print(f"Object mapping timed out for {video_path}", color=FontColor.WARNING)
            return False, None
        except Exception as e:
            print(f"Object mapping error: {e}", color=FontColor.WARNING)
            return False, None
    else:
        print(f"\n[Step 2/3] Object map already exists, skipping...", color=FontColor.INFO)
    
    # Step 3: Create virtual object map (.txt file)
    if not os.path.exists(txt_output):
        print(f"\n[Step 3/3] Creating virtual object map...", color=FontColor.INFO)
        try:
            cmd = [
                sys.executable, "create_virtual_object_map.py",
                "--input", os.path.join(objects_output, "object_map.npz"),
                "--output", objects_output,
                "--distance_threshold", str(distance_threshold)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode != 0:
                print(f"Virtual map creation failed: {result.stderr}", color=FontColor.WARNING)
                return False, None
        except subprocess.TimeoutExpired:
            print(f"Virtual map creation timed out", color=FontColor.WARNING)
            return False, None
        except Exception as e:
            print(f"Virtual map creation error: {e}", color=FontColor.WARNING)
            return False, None
    else:
        print(f"\n[Step 3/3] Virtual object list already exists, skipping...", color=FontColor.INFO)
    
    if os.path.exists(txt_output):
        print(f"\n✓ Success! Object map saved to: {txt_output}", color=FontColor.INFO)
        return True, txt_output
    else:
        print(f"\n✗ Failed: .txt file not created", color=FontColor.WARNING)
        return False, None


def main():
    parser = argparse.ArgumentParser(
        description="Batch process videos to create object maps"
    )
    parser.add_argument("--dataset_path", type=str, required=True,
                       help="Path to dataset folder containing videos")
    parser.add_argument("--output_base", type=str, default=None,
                       help="Base output directory (default: dataset_path + '_result_objects_map')")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                       help="SLAM config file path")
    parser.add_argument("--yolo_model_size", type=str, default="m",
                       choices=["n", "s", "m", "l", "x"],
                       help="YOLO-World model size")
    parser.add_argument("--conf_threshold", type=float, default=0.25,
                       help="YOLO confidence threshold")
    parser.add_argument("--distance_threshold", type=float, default=1.0,
                       help="Distance threshold for grouping objects")
    parser.add_argument("--skip_slam", action="store_true",
                       help="Skip SLAM if results already exist")
    parser.add_argument("--max_videos", type=int, default=None,
                       help="Maximum number of videos to process")
    parser.add_argument("--start_from", type=int, default=0,
                       help="Start from video index N (for resuming)")
    parser.add_argument("--filter_json", type=str, default=None,
                       help="Path to JSON file with scene_ids to filter videos (e.g., SQA questions JSON)")
    
    args = parser.parse_args()
    
    # Set output base
    if args.output_base is None:
        dataset_name = Path(args.dataset_path).name
        parent_dir = Path(args.dataset_path).parent
        args.output_base = os.path.join(parent_dir, f"{dataset_name}_result_objects_map")
    
    os.makedirs(args.output_base, exist_ok=True)
    
    # Find all videos
    print(f"Searching for videos in: {args.dataset_path}", color=FontColor.INFO)
    video_files = find_video_files(args.dataset_path, filter_json_path=args.filter_json)
    
    if len(video_files) == 0:
        print(f"No video files found in {args.dataset_path}", color=FontColor.WARNING)
        return
    
    print(f"Found {len(video_files)} video files", color=FontColor.INFO)
    
    # Filter videos if needed
    if args.start_from > 0:
        video_files = video_files[args.start_from:]
        print(f"Starting from video {args.start_from + 1}", color=FontColor.INFO)
    
    if args.max_videos:
        video_files = video_files[:args.max_videos]
        print(f"Processing first {args.max_videos} videos", color=FontColor.INFO)
    
    # Process each video
    successful = 0
    failed = 0
    results = []
    
    start_time = time.time()
    
    for i, video_path in enumerate(video_files, 1):
        print(f"\n{'#'*80}", color=FontColor.INFO)
        print(f"Video {i}/{len(video_files)}: {os.path.basename(video_path)}", color=FontColor.INFO)
        print(f"{'#'*80}", color=FontColor.INFO)
        
        success, txt_path = process_single_video(
            video_path,
            args.output_base,
            args.config,
            args.yolo_model_size,
            args.conf_threshold,
            args.distance_threshold,
            args.skip_slam
        )
        
        if success:
            successful += 1
            results.append((video_path, txt_path, "success"))
        else:
            failed += 1
            results.append((video_path, None, "failed"))
    
    # Summary
    elapsed_time = time.time() - start_time
    print(f"\n{'='*80}", color=FontColor.INFO)
    print("Batch Processing Summary", color=FontColor.INFO)
    print(f"{'='*80}", color=FontColor.INFO)
    print(f"Total videos: {len(video_files)}", color=FontColor.INFO)
    print(f"Successful: {successful}", color=FontColor.INFO)
    print(f"Failed: {failed}", color=FontColor.INFO)
    print(f"Total time: {elapsed_time/60:.1f} minutes", color=FontColor.INFO)
    print(f"Average time per video: {elapsed_time/len(video_files)/60:.1f} minutes", color=FontColor.INFO)
    
    # Save summary
    summary_path = os.path.join(args.output_base, "processing_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("Batch Processing Summary\n")
        f.write("="*80 + "\n\n")
        f.write(f"Dataset: {args.dataset_path}\n")
        f.write(f"Output: {args.output_base}\n")
        f.write(f"Total videos: {len(video_files)}\n")
        f.write(f"Successful: {successful}\n")
        f.write(f"Failed: {failed}\n")
        f.write(f"Total time: {elapsed_time/60:.1f} minutes\n\n")
        f.write("Results:\n")
        f.write("-"*80 + "\n")
        for video_path, txt_path, status in results:
            f.write(f"{status.upper()}: {os.path.basename(video_path)}\n")
            if txt_path:
                f.write(f"  -> {txt_path}\n")
    
    print(f"\nSummary saved to: {summary_path}", color=FontColor.INFO)
    print(f"Output base directory: {args.output_base}", color=FontColor.INFO)


if __name__ == "__main__":
    main()

