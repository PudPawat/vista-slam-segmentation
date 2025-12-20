#!/usr/bin/env python3
"""
Test script for Attribute Segmentation.
Segments objects and extracts attributes (color, size, material, etc.)
"""

import argparse
import cv2
import numpy as np
from vista_slam.attribute_segmentation import create_attribute_segmentation
import os


def test_image(image_path: str,
               output_path: str = None,
               yolo_model: str = "yolov8m-seg",
               clip_model: str = "ViT-B/32",
               device: str = "cuda",
               conf_threshold: float = 0.25,
               extract_attributes: bool = True):
    """
    Test attribute segmentation on a single image.
    
    Args:
        image_path: Path to input image
        output_path: Path to save output image (optional)
        yolo_model: YOLO model name
        clip_model: CLIP model name
        device: Device to use
        conf_threshold: YOLO confidence threshold
        extract_attributes: Whether to extract attributes
    """
    print(f"Loading image: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    print("Initializing Attribute Segmentation model...")
    segmenter = create_attribute_segmentation(
        yolo_model=yolo_model,
        clip_model=clip_model,
        device=device,
        conf_threshold=conf_threshold
    )
    
    print("Segmenting objects and extracting attributes...")
    objects = segmenter.segment_with_attributes(
        image_rgb,
        extract_attributes=extract_attributes
    )
    
    print(f"\nFound {len(objects)} objects:")
    print("=" * 80)
    
    for i, obj in enumerate(objects):
        print(f"\nObject {i+1}:")
        print(f"  Class: {obj['class_name']}")
        print(f"  Confidence: {obj['confidence']:.3f}")
        print(f"  BBox: {obj['bbox']}")
        
        if extract_attributes:
            attrs = obj['attributes']
            print(f"  Color: {attrs['color']}")
            print(f"  Size: {attrs['size']} (relative: {attrs['relative_size']:.3f})")
            print(f"  Material: {attrs['material']}")
            print(f"  Description: {obj['description']}")
            
            # Show top color scores
            if attrs.get('color_scores'):
                top_colors = sorted(attrs['color_scores'].items(), 
                                  key=lambda x: x[1], reverse=True)[:3]
                print(f"  Top colors: {', '.join([f'{c}({s:.2f})' for c, s in top_colors])}")
    
    print("\n" + "=" * 80)
    
    # Visualize
    print("Creating visualization...")
    vis_image = segmenter.visualize(image_rgb, objects, show_attributes=True)
    vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
    
    if output_path:
        cv2.imwrite(output_path, vis_image_bgr)
        print(f"Saved visualization to: {output_path}")
    else:
        # Show in window
        cv2.imshow("Attribute Segmentation", vis_image_bgr)
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def test_video(video_path: str,
               output_path: str = None,
               yolo_model: str = "yolov8m-seg",
               clip_model: str = "ViT-B/32",
               device: str = "cuda",
               conf_threshold: float = 0.25,
               extract_attributes: bool = True,
               max_frames: int = None,
               frame_skip: int = 1):
    """
    Test attribute segmentation on a video.
    
    Args:
        video_path: Path to input video
        output_path: Path to save output video (optional)
        yolo_model: YOLO model name
        clip_model: CLIP model name
        device: Device to use
        conf_threshold: YOLO confidence threshold
        extract_attributes: Whether to extract attributes
        max_frames: Maximum number of frames to process
        frame_skip: Process every Nth frame
    """
    print(f"Loading video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Setup video writer if output path provided
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Will save to: {output_path}")
    
    print("Initializing Attribute Segmentation model...")
    segmenter = create_attribute_segmentation(
        yolo_model=yolo_model,
        clip_model=clip_model,
        device=device,
        conf_threshold=conf_threshold
    )
    
    frame_count = 0
    processed_count = 0
    
    print("\nProcessing video...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_skip != 0:
            frame_count += 1
            continue
        
        if max_frames and processed_count >= max_frames:
            break
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Segment and extract attributes
        objects = segmenter.segment_with_attributes(
            frame_rgb,
            extract_attributes=extract_attributes
        )
        
        # Visualize
        vis_image = segmenter.visualize(frame_rgb, objects, show_attributes=True)
        vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
        
        if writer:
            writer.write(vis_image_bgr)
        
        # Print progress
        if processed_count % 10 == 0:
            print(f"Frame {frame_count}/{total_frames}: Found {len(objects)} objects")
            if objects:
                for obj in objects[:2]:  # Show first 2 objects
                    print(f"  - {obj['description']} ({obj['confidence']:.2f})")
        
        frame_count += 1
        processed_count += 1
    
    cap.release()
    if writer:
        writer.release()
        print(f"\nSaved output video to: {output_path}")
    
    print(f"Processed {processed_count} frames")


def main():
    parser = argparse.ArgumentParser(
        description="Test Attribute Segmentation - Extract object attributes (color, size, material)"
    )
    parser.add_argument("input", type=str, help="Input image or video path")
    parser.add_argument("--output", type=str, default=None,
                       help="Output image/video path (optional)")
    parser.add_argument("--yolo_model", type=str, default="yolov8m-seg",
                       help="YOLO model name (default: yolov8m-seg)")
    parser.add_argument("--clip_model", type=str, default="ViT-B/32",
                       help="CLIP model name: ViT-B/32, ViT-L/14, RN50 (default: ViT-B/32)")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device: cuda or cpu (default: cuda)")
    parser.add_argument("--conf_threshold", type=float, default=0.25,
                       help="YOLO confidence threshold (default: 0.25)")
    parser.add_argument("--no_attributes", action="store_true",
                       help="Skip attribute extraction (faster)")
    parser.add_argument("--max_frames", type=int, default=None,
                       help="Maximum frames to process (for video)")
    parser.add_argument("--frame_skip", type=int, default=1,
                       help="Process every Nth frame (for video, default: 1)")
    
    args = parser.parse_args()
    
    # Check if input is image or video
    ext = os.path.splitext(args.input)[1].lower()
    is_video = ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    
    extract_attributes = not args.no_attributes
    
    try:
        if is_video:
            test_video(
                args.input,
                args.output,
                args.yolo_model,
                args.clip_model,
                args.device,
                args.conf_threshold,
                extract_attributes,
                args.max_frames,
                args.frame_skip
            )
        else:
            test_image(
                args.input,
                args.output,
                args.yolo_model,
                args.clip_model,
                args.device,
                args.conf_threshold,
                extract_attributes
            )
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

