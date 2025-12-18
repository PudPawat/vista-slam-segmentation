#!/usr/bin/env python3
"""
Test script for SAM2 video inference.
This script tests SAM2 video segmentation on a video file.
"""

import numpy as np
import cv2
import argparse
import os
import sys
from typing import List

try:
    from vista_slam.sam2_inference import SAM2Inference, create_sam2_inference
except ImportError as e:
    print(f"Error importing SAM2 inference: {e}")
    print("Make sure SAM2 is installed: pip install git+https://github.com/facebookresearch/sam2.git")
    sys.exit(1)


def load_video_frames(video_path: str, max_frames: int = None) -> List[np.ndarray]:
    """
    Load frames from video file.
    
    Args:
        video_path: Path to video file
        max_frames: Maximum number of frames to load (None for all)
    
    Returns:
        List of frames as RGB numpy arrays
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    frames = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if max_frames is not None and frame_count >= max_frames:
            break
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
        frame_count += 1
    
    cap.release()
    print(f"Loaded {len(frames)} frames from video")
    return frames


def test_sam2_video(video_path: str, 
                   config_file: str = None,
                   checkpoint_path: str = None,
                   max_frames: int = 50,
                   output_dir: str = "output_sam2_video"):
    """
    Test SAM2 video inference.
    """
    print("=" * 60)
    print("Testing SAM2 Video Inference")
    print("=" * 60)
    
    # Load video frames
    print(f"\nLoading video: {video_path}")
    frames = load_video_frames(video_path, max_frames=max_frames)
    
    if len(frames) == 0:
        print("Error: No frames loaded from video")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create SAM2 video inference
    try:
        if config_file and checkpoint_path:
            sam2 = SAM2Inference(config_file, checkpoint_path, device="cuda", model_type="video")
        else:
            print("Using default SAM2 model (sam2.1_hiera_tiny)")
            sam2 = create_sam2_inference(model_name="sam2.1_hiera_tiny", device="cuda", model_type="video")
    except Exception as e:
        print(f"Error creating SAM2 inference: {e}")
        print("\nTo fix this:")
        print("1. Install SAM2: pip install git+https://github.com/facebookresearch/sam2.git")
        print("2. Download checkpoint from: https://github.com/facebookresearch/sam2")
        print("3. Place checkpoint in pretrains/ directory")
        return
    
    # Initialize video state
    # Option 1: Use video path directly (more efficient)
    print("\nInitializing video state...")
    state = sam2.init_video(video_path=video_path)
    print(f"Video state initialized from video file")
    
    # Option 2: Use frames (creates temporary directory)
    # state = sam2.init_video(frames=frames)
    # print(f"Video state initialized with {len(frames)} frames")
    
    # Add prompt on first frame (center point)
    print("\nAdding prompt on first frame...")
    h, w = frames[0].shape[:2]
    center_point = [[w // 2, h // 2]]
    point_labels = [1]  # Foreground
    
    frame_idx, object_ids, masks = sam2.add_video_prompt(
        state, 
        frame_idx=0,
        object_id=1,
        points=center_point,
        point_labels=point_labels
    )
    print(f"Added prompt at frame {frame_idx}, detected {len(object_ids)} objects")
    
    # Store results for all frames
    all_results = {}
    all_results[frame_idx] = {
        'masks': masks,
        'object_ids': object_ids
    }
    
    # Propagate through video
    print("\nPropagating through video...")
    for frame_idx, object_ids, masks in sam2.propagate_video(state):
        all_results[frame_idx] = {
            'masks': masks,
            'object_ids': object_ids
        }
        if (frame_idx + 1) % 10 == 0:
            print(f"Processed frame {frame_idx + 1}/{len(frames)}")
    
    # Visualize and save results
    print("\nVisualizing and saving results...")
    for frame_idx, result in all_results.items():
        frame = frames[frame_idx]
        masks = result['masks']
        
        # Visualize masks
        vis_image = sam2.visualize_masks(frame, masks, alpha=0.5)
        
        # Save frame
        output_path = os.path.join(output_dir, f"frame_{frame_idx:06d}_segmented.jpg")
        vis_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, vis_bgr)
    
    print(f"\nSaved {len(all_results)} segmented frames to {output_dir}/")
    
    # Create output video
    print("\nCreating output video...")
    output_video_path = os.path.join(output_dir, "segmented_video.mp4")
    if len(frames) > 0:
        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, 20.0, (w, h))
        
        for frame_idx in sorted(all_results.keys()):
            frame = frames[frame_idx]
            masks = all_results[frame_idx]['masks']
            vis_image = sam2.visualize_masks(frame, masks, alpha=0.5)
            vis_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
            out.write(vis_bgr)
        
        out.release()
        print(f"Output video saved to: {output_video_path}")
    
    print("\n" + "=" * 60)
    print("SAM2 Video Inference Test Complete!")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Test SAM2 video inference")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--config", type=str, default=None, help="Path to SAM2 config file")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to SAM2 checkpoint")
    parser.add_argument("--model", type=str, default="sam2.1_hiera_tiny", 
                       help="Model name (sam2.1_hiera_tiny, sam2.1_hiera_small, etc.)")
    parser.add_argument("--max_frames", type=int, default=50, 
                       help="Maximum number of frames to process (default: 50)")
    parser.add_argument("--output", type=str, default="output_sam2_video",
                       help="Output directory for results")
    
    args = parser.parse_args()
    
    test_sam2_video(
        args.video,
        args.config,
        args.checkpoint,
        max_frames=args.max_frames,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()

