# SAM2 Integration for ViSTA-SLAM

This guide explains how to integrate SAM2 (Segment Anything Model 2) into ViSTA-SLAM for object segmentation and mapping.

## Overview

SAM2 allows you to:
- Segment objects in SLAM keyframes
- Map objects into the 3D point cloud
- Track objects across frames
- Query objects in the SLAM map

## Installation

### Step 1: Install SAM2

```bash
pip install git+https://github.com/facebookresearch/sam2.git
```

Or use the setup script:

```bash
bash scripts/setup_sam2.sh
```

### Step 2: Download SAM2 Checkpoint

Download a SAM2 checkpoint model. Recommended: `sam2.1_hiera_tiny` (fastest, 38.9M parameters)

```bash
# Create pretrains directory if it doesn't exist
mkdir -p pretrains

# Download checkpoint (example for tiny model)
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt -O pretrains/sam2.1_hiera_tiny.pt
```

**Available Models:**
- `sam2.1_hiera_tiny` (38.9M) - Fastest, good for real-time
- `sam2.1_hiera_small` (46M) - Balanced
- `sam2.1_hiera_base_plus` (80.8M) - Better accuracy
- `sam2.1_hiera_large` (224.4M) - Most accurate, slower

### Step 3: Clone SAM2 Repository (for config files)

```bash
cd ..
git clone https://github.com/facebookresearch/sam2.git
# Config files will be in sam2/configs/
```

Or download just the config files you need.

## Quick Test

### Test Image Inference

Test SAM2 inference on a single image:

```bash
python test_sam2_inference.py --image <path_to_image>
```

Example:
```bash
python test_sam2_inference.py --image video/test/frame_000000.jpg
```

This will:
1. Load the image
2. Run SAM2 segmentation
3. Save visualization to `test_sam2_output.jpg`

### Test Video Inference

Test SAM2 video inference on a video file:

```bash
python test_sam2_video.py --video <path_to_video> [--max_frames N]
```

Example:
```bash
python test_sam2_video.py --video video/test/scene0000_00.mp4 --max_frames 50
```

This will:
1. Load video frames
2. Initialize SAM2 video predictor
3. Add prompt on first frame
4. Propagate segmentation through all frames
5. Save segmented frames and output video to `output_sam2_video/`

## Usage

### Basic Usage in Python

```python
from vista_slam.sam2_inference import create_sam2_inference
import cv2
import numpy as np

# Create SAM2 inference
sam2 = create_sam2_inference(
    model_name="sam2.1_hiera_tiny",
    device="cuda",
    model_type="image"
)

# Load image
image = cv2.imread("path/to/image.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Segment with point prompt
result = sam2.segment_image(
    image_rgb,
    points=[[320, 240]],  # (x, y) coordinates
    point_labels=[1],     # 1 = foreground, 0 = background
    multimask_output=True
)

# Get best mask
best_mask = result['masks'][np.argmax(result['scores'])]

# Visualize
vis_image = sam2.visualize_masks(image_rgb, best_mask, alpha=0.5)
cv2.imwrite("output.jpg", cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
```

### Advanced Usage

```python
# Get all segments using grid
all_segments = sam2.get_all_segments(image_rgb, num_points=9)

# Segment with bounding box
result = sam2.segment_image(
    image_rgb,
    boxes=[[100, 100, 300, 300]],  # [x1, y1, x2, y2]
    multimask_output=False
)
```

### Video Inference

For video sequences, use the video predictor:

```python
from vista_slam.sam2_inference import create_sam2_inference
import cv2

# Create video predictor
sam2 = create_sam2_inference(
    model_name="sam2.1_hiera_tiny",
    device="cuda",
    model_type="video"  # Important: use "video" for video sequences
)

# Load video frames
cap = cv2.VideoCapture("path/to/video.mp4")
frames = []
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
cap.release()

# Initialize video state
state = sam2.init_video(frames)

# Add prompt on first frame (center point)
h, w = frames[0].shape[:2]
frame_idx, object_ids, masks = sam2.add_video_prompt(
    state,
    frame_idx=0,
    object_id=1,
    points=[[w//2, h//2]],
    point_labels=[1]
)

# Propagate through video
for frame_idx, object_ids, masks in sam2.propagate_video(state):
    # Process masks for each frame
    vis_image = sam2.visualize_masks(frames[frame_idx], masks, alpha=0.5)
    # Save or use the visualization
    pass
```

## Integration with SLAM

The SAM2 inference module is ready to be integrated into the SLAM pipeline. The next step is to:

1. Run SAM2 on each keyframe during SLAM processing
2. Map segmented objects to 3D points using depth information
3. Store object masks and metadata with SLAM results
4. Enable object queries in the map

## API Reference

### `SAM2Inference` Class

#### `__init__(config_file, checkpoint_path, device="cuda", model_type="image")`
Initialize SAM2 model.

- `config_file`: Path to SAM2 YAML config file
- `checkpoint_path`: Path to SAM2 checkpoint (.pt file)
- `device`: "cuda" or "cpu"
- `model_type`: "image" for single images, "video" for video sequences

#### `segment_image(image, points=None, point_labels=None, boxes=None, multimask_output=True)`
Segment objects in a single image.

- `image`: RGB image array (H, W, 3), uint8
- `points`: List of (x, y) coordinates
- `point_labels`: List of labels (1=foreground, 0=background)
- `boxes`: List of bounding boxes [[x1, y1, x2, y2], ...]
- Returns: Dict with 'masks', 'scores', 'logits'

#### `get_all_segments(image, num_points=9)`
Get all segments using a grid of points.

- `image`: RGB image array
- `num_points`: Number of grid points (e.g., 9 for 3x3)
- Returns: Dict with all detected segments

#### `visualize_masks(image, masks, alpha=0.5)`
Visualize masks on image.

- `image`: Original RGB image
- `masks`: Boolean mask array (N, H, W) or (H, W)
- `alpha`: Transparency (0-1)
- Returns: Image with masks overlaid

#### `init_video(frames)`
Initialize video state for video predictor.

- `frames`: List of video frames (each as RGB numpy array)
- Returns: Video state object

#### `add_video_prompt(state, frame_idx, object_id, points=None, point_labels=None, boxes=None)`
Add prompt to a video frame.

- `state`: Video state from `init_video()`
- `frame_idx`: Frame index where prompt is added
- `object_id`: Object identifier
- `points`: List of (x, y) coordinates
- `point_labels`: List of labels (1=foreground, 0=background)
- `boxes`: List of bounding boxes
- Returns: Tuple of (frame_idx, object_ids, masks)

#### `propagate_video(state)`
Propagate prompts through entire video.

- `state`: Video state from `init_video()`
- Yields: (frame_idx, object_ids, masks) for each frame

## Troubleshooting

### Import Error
If you get `ImportError: No module named 'sam2'`:
```bash
pip install git+https://github.com/facebookresearch/sam2.git
```

### Checkpoint Not Found
Make sure the checkpoint file is in the correct location:
- Expected: `pretrains/sam2.1_hiera_tiny.pt`
- Or specify path manually in code

### CUDA Out of Memory
- Use smaller model (`sam2.1_hiera_tiny`)
- Process images at lower resolution
- Use CPU mode (slower but uses less memory)

### Config File Not Found
Download SAM2 repository or specify config file path manually:
```python
sam2 = SAM2Inference(
    config_file="path/to/sam2/configs/sam2.1/sam2.1_hiera_tiny.yaml",
    checkpoint_path="pretrains/sam2.1_hiera_tiny.pt"
)
```

## Next Steps

1. **Integrate into SLAM pipeline**: Modify `run_video_simple.py` to run SAM2 on keyframes
2. **Map objects to 3D**: Use depth maps to project object masks to 3D points
3. **Object tracking**: Track objects across frames using SAM2 video predictor
4. **Save object data**: Store object masks and metadata with SLAM results
5. **Visualization**: Add object visualization to Rerun viewer

## References

- SAM2 GitHub: https://github.com/facebookresearch/sam2
- SAM2 Paper: https://arxiv.org/abs/2408.00714
- SAM2 Demo: https://sam2.metademolab.com/demo

