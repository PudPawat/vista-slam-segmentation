#!/usr/bin/env python3

import torch
import numpy as np
from vista_slam.utils.slam_utils import FontColor, print_msg
from vista_slam.slam import OnlineSLAM
import cv2
import os

print("Testing ViSTA-SLAM inference...")

# Load a single image
image_path = "datasets/7scenes/redkitchen/seq-01/frame-000000.color.png"
if not os.path.exists(image_path):
    print("Image not found:", image_path)
    exit(1)

# Load image with OpenCV
img = cv2.imread(image_path, cv2.IMREAD_COLOR)
if img is None:
    print("Failed to load image")
    exit(1)

print(f"Loaded image shape: {img.shape}")
print(f"Image type: {type(img)}")

# Convert to RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
print(f"Converted to RGB, shape: {img.shape}")

# Convert to tensor and normalize
img_tensor = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
img_tensor = (img_tensor - 0.5) / 0.5
img_tensor = img_tensor.unsqueeze(0)

print(f"Tensor shape: {img_tensor.shape}")

# Create grayscale version for flow tracking
img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
print(f"Grayscale shape: {img_gray.shape}, dtype: {img_gray.dtype}")

# Try to initialize SLAM
try:
    slam = OnlineSLAM(
        ckpt_path='pretrains/frontend_sta_weights.pth',
        vocab_path='pretrains/ORBvoc.txt',
        verbose=True,
        max_view_num=10,
        neighbor_edge_num=3,
        loop_edge_num=3,
        loop_dist_min=40,
        loop_nms=40,
        loop_cand_thresh_neighbor=5,
        conf_thres=4.2,
        rel_pose_thres=0.75,
        flow_thres=5.0,
        pgo_every=500
    )
    print("SLAM initialized successfully")
except Exception as e:
    print(f"Failed to initialize SLAM: {e}")
    exit(1)

# Try to process the image
try:
    img_shape = torch.tensor(img.shape[:2]).unsqueeze(0)
    input_value = {'rgb': img_tensor, 'shape': img_shape, 'gray': img_gray, 'view_name': 'test_image.png'}

    result = slam.step(input_value, force_pgo=False)
    print(f"SLAM step completed, result: {result}")
    print(f"Current view count: {slam.view_num}")

except Exception as e:
    print(f"Failed to process image: {e}")
    import traceback
    traceback.print_exc()

print("Test completed.")
