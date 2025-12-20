#!/usr/bin/env python3
"""
Test YOLO-World segmentation with attribute extraction.
YOLO-World is better than YOLO+CLIP for open-vocabulary understanding.
"""

import argparse
import cv2
import numpy as np
from vista_slam.yolo_world_segmentation import create_yolo_world_segmentation
import os


def test_image(image_path: str,
               output_path: str = None,
               model_size: str = "m",
               device: str = "cuda",
               conf_threshold: float = 0.25,
               extract_attributes: bool = True,
               custom_classes: list = None):
    """Test YOLO-World on a single image."""
    print(f"Loading image: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    print("Initializing YOLO-World model...")
    segmenter = create_yolo_world_segmentation(
        model_size=model_size,
        device=device,
        conf_threshold=conf_threshold
    )
    
    print("Segmenting objects and extracting attributes...")
    objects = segmenter.segment_with_attributes(
        image_rgb,
        extract_attributes=extract_attributes,
        custom_classes=custom_classes
    )
    
    print(f"\nFound {len(objects)} objects:")
    print("=" * 80)
    
    for i, obj in enumerate(objects):
        print(f"\nObject {i+1}:")
        print(f"  Class: {obj['class_name']}")
        print(f"  Confidence: {obj['confidence']:.3f}")
        print(f"  Description: {obj['description']}")
        
        if extract_attributes:
            attrs = obj['attributes']
            print(f"  Color: {attrs['color']}")
            print(f"  Size: {attrs['size']} (relative: {attrs['relative_size']:.3f})")
            print(f"  Material: {attrs['material']}")
    
    print("\n" + "=" * 80)
    
    # Visualize
    print("Creating visualization...")
    vis_image = segmenter.visualize(image_rgb, objects, show_attributes=True)
    vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
    
    if output_path:
        cv2.imwrite(output_path, vis_image_bgr)
        print(f"Saved visualization to: {output_path}")
    else:
        cv2.imshow("YOLO-World Segmentation", vis_image_bgr)
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def test_video(video_path: str,
               output_path: str = None,
               model_size: str = "m",
               device: str = "cuda",
               conf_threshold: float = 0.25,
               extract_attributes: bool = True,
               max_frames: int = None,
               frame_skip: int = 1,
               custom_classes: list = None):
    """Test YOLO-World on a video."""
    print(f"Loading video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Will save to: {output_path}")
    
    print("Initializing YOLO-World model...")
    segmenter = create_yolo_world_segmentation(
        model_size=model_size,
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
        
        objects = segmenter.segment_with_attributes(
            frame_rgb,
            extract_attributes=extract_attributes,
            custom_classes=custom_classes
        )
        
        vis_image = segmenter.visualize(frame_rgb, objects, show_attributes=True)
        vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
        
        if writer:
            writer.write(vis_image_bgr)
        
        if processed_count % 10 == 0:
            print(f"Frame {frame_count}/{total_frames}: Found {len(objects)} objects")
            if objects:
                for obj in objects[:2]:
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
        description="Test YOLO-World Segmentation - Better than YOLO+CLIP"
    )
    parser.add_argument("input", type=str, help="Input image or video path")
    parser.add_argument("--output", type=str, default=None,
                       help="Output image/video path")
    parser.add_argument("--model_size", type=str, default="m",
                       choices=["n", "s", "m", "l", "x"],
                       help="Model size: n(nano), s(small), m(medium), l(large), x(xlarge)")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device: cuda or cpu")
    parser.add_argument("--conf_threshold", type=float, default=0.25,
                       help="Confidence threshold")
    parser.add_argument("--no_attributes", action="store_true",
                       help="Skip attribute extraction")
    parser.add_argument("--max_frames", type=int, default=None,
                       help="Maximum frames to process (for video)")
    parser.add_argument("--frame_skip", type=int, default=1,
                       help="Process every Nth frame (for video)")
    parser.add_argument("--custom_classes", type=str, nargs="+", default=None,
                       help="Custom classes for YOLO-World (e.g., 'black table' 'large chair')")
    
    args = parser.parse_args()
    
    ext = os.path.splitext(args.input)[1].lower()
    is_video = ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    
    extract_attributes = not args.no_attributes
    
    try:
        if is_video:
            test_video(
                args.input,
                args.output,
                args.model_size,
                args.device,
                args.conf_threshold,
                extract_attributes,
                args.max_frames,
                args.frame_skip,
                args.custom_classes
            )
        else:
            test_image(
                args.input,
                args.output,
                args.model_size,
                args.device,
                args.conf_threshold,
                extract_attributes,
                args.custom_classes
            )
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

