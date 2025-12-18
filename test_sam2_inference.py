#!/usr/bin/env python3
"""
Test script for SAM2 inference.
This script tests the SAM2 integration with a sample image.
"""

import numpy as np
import cv2
import argparse
import os
import sys

try:
    from vista_slam.sam2_inference import SAM2Inference, create_sam2_inference
except ImportError as e:
    print(f"Error importing SAM2 inference: {e}")
    print("Make sure SAM2 is installed: pip install git+https://github.com/facebookresearch/sam2.git")
    sys.exit(1)


def test_sam2_basic(image_path: str, config_file: str = None, checkpoint_path: str = None):
    """
    Test basic SAM2 inference on a single image.
    """
    print("=" * 60)
    print("Testing SAM2 Inference")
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
    
    # Create SAM2 inference
    try:
        if config_file and checkpoint_path:
            sam2 = SAM2Inference(config_file, checkpoint_path, device="cuda", model_type="image")
        else:
            print("Using default SAM2 model (sam2.1_hiera_tiny)")
            sam2 = create_sam2_inference(model_name="sam2.1_hiera_tiny", device="cuda", model_type="image")
    except Exception as e:
        print(f"Error creating SAM2 inference: {e}")
        print("\nTo fix this:")
        print("1. Install SAM2: pip install git+https://github.com/facebookresearch/sam2.git")
        print("2. Download checkpoint from: https://github.com/facebookresearch/sam2")
        print("3. Place checkpoint in pretrains/ directory")
        return
    
    # Test 1: Segment with center point
    print("\nTest 1: Segmenting with center point...")
    h, w = image_rgb.shape[:2]
    center_point = [[w // 2, h // 2]]
    result = sam2.segment_image(
        image_rgb,
        points=center_point,
        point_labels=[1],
        multimask_output=True
    )
    print(f"Found {len(result['masks'])} masks")
    print(f"Mask scores: {result['scores']}")
    
    # Visualize best mask
    best_mask_idx = np.argmax(result['scores'])
    best_mask = result['masks'][best_mask_idx]
    vis_image = sam2.visualize_masks(image_rgb, best_mask, alpha=0.5)
    
    # Save visualization
    output_path = "test_sam2_output.jpg"
    vis_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, vis_bgr)
    print(f"Saved visualization to: {output_path}")
    
    # Test 2: Get all segments with grid
    print("\nTest 2: Getting all segments with grid...")
    all_segments = sam2.get_all_segments(image_rgb, num_points=9)
    print(f"Found {len(all_segments['masks'])} segments")
    
    # Visualize all segments
    vis_all = sam2.visualize_masks(image_rgb, all_segments['masks'], alpha=0.4)
    output_all_path = "test_sam2_all_segments.jpg"
    vis_all_bgr = cv2.cvtColor(vis_all, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_all_path, vis_all_bgr)
    print(f"Saved all segments visualization to: {output_all_path}")
    
    print("\n" + "=" * 60)
    print("SAM2 Inference Test Complete!")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Test SAM2 inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--config", type=str, default=None, help="Path to SAM2 config file")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to SAM2 checkpoint")
    parser.add_argument("--model", type=str, default="sam2.1_hiera_tiny", 
                       help="Model name (sam2.1_hiera_tiny, sam2.1_hiera_small, etc.)")
    
    args = parser.parse_args()
    
    test_sam2_basic(args.image, args.config, args.checkpoint)


if __name__ == "__main__":
    main()

