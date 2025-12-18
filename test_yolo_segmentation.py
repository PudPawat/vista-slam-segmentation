#!/usr/bin/env python3
"""
Test script for YOLO segmentation.
This script tests YOLO segmentation on images and videos.
"""

import numpy as np
import cv2
import argparse
import os
import sys

try:
    from vista_slam.yolo_segmentation import YOLOSegmentation, create_yolo_segmentation
except ImportError as e:
    print(f"Error importing YOLO segmentation: {e}")
    print("Make sure ultralytics is installed: pip install ultralytics")
    sys.exit(1)


def test_yolo_image(image_path: str, 
                   model_name: str = "yolov8m-seg",
                   output_path: str = "test_yolo_output.jpg"):
    """
    Test YOLO segmentation on a single image.
    """
    print("=" * 60)
    print("Testing YOLO Segmentation on Image")
    print("=" * 60)
    
    # Load image
    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        return
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image: {image_path}")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    print(f"Loaded image: {image_rgb.shape}")
    
    # Create YOLO segmentation
    try:
        print(f"Loading YOLO model: {model_name}")
        yolo = create_yolo_segmentation(model_name=model_name, device="cuda")
    except Exception as e:
        print(f"Error creating YOLO segmentation: {e}")
        print("\nTo fix this:")
        print("1. Install ultralytics: pip install ultralytics")
        print("2. The model will be downloaded automatically on first use")
        return
    
    # Run segmentation
    print("\nRunning segmentation...")
    result = yolo.segment_image(image_rgb)
    
    print(f"\nDetected {len(result['scores'])} objects")
    if len(result['scores']) > 0:
        print(f"Classes: {result['class_names']}")
        print(f"Scores: {result['scores']}")
    
    # Visualize results
    print("\nVisualizing results...")
    vis_image = yolo.visualize_masks(
        image_rgb,
        masks=result['masks'],
        boxes=result['boxes'],
        scores=result['scores'],
        class_names=result['class_names'],
        alpha=0.5
    )
    
    # Save visualization
    vis_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, vis_bgr)
    print(f"Saved visualization to: {output_path}")
    
    print("\n" + "=" * 60)
    print("YOLO Segmentation Test Complete!")
    print("=" * 60)


def test_yolo_video(video_path: str,
                   model_name: str = "yolov8m-seg",
                   max_frames: int = 50,
                   output_dir: str = "output_yolo_video"):
    """
    Test YOLO segmentation on a video.
    """
    print("=" * 60)
    print("Testing YOLO Segmentation on Video")
    print("=" * 60)
    
    # Load video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create YOLO segmentation
    try:
        print(f"Loading YOLO model: {model_name}")
        yolo = create_yolo_segmentation(model_name=model_name, device="cuda")
    except Exception as e:
        print(f"Error creating YOLO segmentation: {e}")
        return
    
    # Process video
    frame_count = 0
    frames = []
    all_results = []
    
    print(f"\nProcessing video: {video_path}")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if max_frames is not None and frame_count >= max_frames:
            break
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Run segmentation
        result = yolo.segment_video_frame(frame_rgb, frame_idx=frame_count)
        all_results.append(result)
        frames.append(frame_rgb)
        
        # Visualize
        vis_image = yolo.visualize_masks(
            frame_rgb,
            masks=result['masks'],
            boxes=result['boxes'],
            scores=result['scores'],
            class_names=result['class_names'],
            alpha=0.5
        )
        
        # Save frame
        output_path = os.path.join(output_dir, f"frame_{frame_count:06d}_segmented.jpg")
        vis_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, vis_bgr)
        
        frame_count += 1
        if frame_count % 10 == 0:
            print(f"Processed frame {frame_count}")
    
    cap.release()
    
    # Create output video
    if len(frames) > 0:
        print("\nCreating output video...")
        output_video_path = os.path.join(output_dir, "segmented_video.mp4")
        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, 20.0, (w, h))
        
        for i, frame in enumerate(frames):
            vis_image = yolo.visualize_masks(
                frame,
                masks=all_results[i]['masks'],
                boxes=all_results[i]['boxes'],
                scores=all_results[i]['scores'],
                class_names=all_results[i]['class_names'],
                alpha=0.5
            )
            vis_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
            out.write(vis_bgr)
        
        out.release()
        print(f"Output video saved to: {output_video_path}")
    
    print(f"\nProcessed {frame_count} frames")
    print(f"Results saved to: {output_dir}/")
    
    print("\n" + "=" * 60)
    print("YOLO Video Segmentation Test Complete!")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Test YOLO segmentation")
    parser.add_argument("--image", type=str, default=None, help="Path to input image")
    parser.add_argument("--video", type=str, default=None, help="Path to input video")
    parser.add_argument("--model", type=str, default="yolov8m-seg",
                       help="Model name (yolov8n-seg, yolov8s-seg, yolov8m-seg, yolov8l-seg, yolov8x-seg, or yolov11 variants)")
    parser.add_argument("--max_frames", type=int, default=50,
                       help="Maximum number of frames to process (for video)")
    parser.add_argument("--output", type=str, default="output_yolo",
                       help="Output directory or file path")
    
    args = parser.parse_args()
    
    if args.image:
        test_yolo_image(args.image, args.model, args.output)
    elif args.video:
        test_yolo_video(args.video, args.model, args.max_frames, args.output)
    else:
        print("Error: Please provide either --image or --video")
        parser.print_help()


if __name__ == "__main__":
    main()

