# YOLO Segmentation for SLAM

This module provides YOLO-based object segmentation for the SLAM pipeline, using Ultralytics YOLOv8-seg models.

## Installation

```bash
pip install ultralytics
```

The YOLO models will be automatically downloaded on first use.

## Quick Start

### Basic Usage

```python
from vista_slam.yolo_segmentation import create_yolo_segmentation

# Create YOLO segmentation (model will be downloaded automatically)
yolo = create_yolo_segmentation(model_name="yolov8n-seg", device="cuda")

# Segment an image
import cv2
image = cv2.imread("image.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

result = yolo.segment_image(image_rgb)

# Access results
masks = result['masks']        # Segmentation masks (N, H, W) boolean array
boxes = result['boxes']         # Bounding boxes (N, 4) [x1, y1, x2, y2]
scores = result['scores']      # Confidence scores (N,)
class_ids = result['class_ids'] # Class IDs (N,)
class_names = result['class_names'] # Class names (N,)

# Visualize
vis_image = yolo.visualize_masks(
    image_rgb,
    masks=masks,
    boxes=boxes,
    scores=scores,
    class_names=class_names,
    alpha=0.5
)
```

### Video Segmentation

```python
import cv2

cap = cv2.VideoCapture("video.mp4")
yolo = create_yolo_segmentation(model_name="yolov8n-seg", device="cuda")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = yolo.segment_video_frame(frame_rgb)
    
    # Process results...
```

## Available Models

### YOLOv8 Models (Recommended)
- `yolov8n-seg.pt` - Nano (~6MB, fastest, least accurate)
- `yolov8s-seg.pt` - Small (~22MB, fast, moderate accuracy)
- `yolov8m-seg.pt` - Medium (~52MB, **balanced, good accuracy**) **[DEFAULT]**
- `yolov8l-seg.pt` - Large (~88MB, slower, high accuracy)
- `yolov8x-seg.pt` - Extra Large (~136MB, slowest, highest accuracy)

### YOLOv11 Models (Newer, Better Accuracy)
- `yolov11n-seg.pt` - Nano (improved over v8n)
- `yolov11s-seg.pt` - Small (improved over v8s)
- `yolov11m-seg.pt` - Medium (improved over v8m, **recommended for best balance**)
- `yolov11l-seg.pt` - Large (improved over v8l)
- `yolov11x-seg.pt` - Extra Large (improved over v8x)

**Recommendation**: Use `yolov8m-seg` for good balance, or `yolov11m-seg` for better accuracy with similar speed.

## Test Scripts

### Test on Image
```bash
python test_yolo_segmentation.py --image path/to/image.jpg --model yolov8n-seg
```

### Test on Video
```bash
python test_yolo_segmentation.py --video video/test/scene0000_00.mp4 --model yolov8n-seg --max_frames 50
```

## API Reference

### `YOLOSegmentation`

Main class for YOLO segmentation.

#### `__init__(model_path, device, conf_threshold, iou_threshold)`

- `model_path`: Path to YOLO model file or model name (e.g., "yolov8n-seg.pt")
- `device`: "cuda" or "cpu"
- `conf_threshold`: Confidence threshold (0.0-1.0), default 0.25
- `iou_threshold`: IoU threshold for NMS (0.0-1.0), default 0.45

#### `segment_image(image, classes, max_detections)`

Segment objects in a single image.

- `image`: Input image (H, W, 3) RGB or BGR uint8
- `classes`: Optional list of class IDs to detect (None for all)
- `max_detections`: Maximum number of detections (default 300)

Returns dictionary with:
- `masks`: Segmentation masks (N, H, W) boolean array
- `boxes`: Bounding boxes (N, 4) [x1, y1, x2, y2]
- `scores`: Confidence scores (N,)
- `class_ids`: Class IDs (N,)
- `class_names`: Class names (N,)

#### `segment_video_frame(frame, frame_idx, classes, max_detections)`

Segment objects in a video frame (same as `segment_image`).

#### `visualize_masks(image, masks, boxes, scores, class_names, alpha)`

Visualize segmentation masks on image.

- `image`: Original image (H, W, 3) RGB or BGR
- `masks`: Boolean mask array (N, H, W) or (H, W)
- `boxes`: Optional bounding boxes (N, 4)
- `scores`: Optional confidence scores (N,)
- `class_names`: Optional class names (N,)
- `alpha`: Mask transparency (0.0-1.0), default 0.5

Returns visualized image (RGB format).

## Integration with SLAM

To integrate YOLO segmentation into the SLAM pipeline:

1. Initialize YOLO segmentation in your SLAM class
2. Run segmentation on keyframes
3. Store masks and metadata with SLAM results
4. Map segmented objects to 3D using depth information

Example integration:

```python
from vista_slam.yolo_segmentation import create_yolo_segmentation

class OnlineSLAM:
    def __init__(self, ...):
        # ... existing initialization ...
        self.yolo_seg = create_yolo_segmentation(
            model_name="yolov8n-seg",
            device=self.device
        )
    
    def process_keyframe(self, image, depth=None):
        # Run SLAM
        # ... existing SLAM code ...
        
        # Run object segmentation
        seg_result = self.yolo_seg.segment_image(image)
        
        # Map objects to 3D if depth available
        if depth is not None:
            object_points_3d = self.map_objects_to_3d(
                seg_result['masks'],
                depth
            )
        
        return seg_result
```

## Advantages over SAM2

- **Stability**: YOLO is more stable and doesn't crash
- **Speed**: Faster inference, especially on GPU
- **Ease of use**: Simpler API, automatic model download
- **Class information**: Provides object class names (person, car, etc.)
- **No complex initialization**: Works out of the box

## Troubleshooting

### Model download fails
- Check internet connection
- Models are downloaded to current directory by default
- You can manually download from: https://github.com/ultralytics/assets/releases

### CUDA out of memory
- Use a smaller model (yolov8n-seg instead of yolov8x-seg)
- Reduce `max_detections` parameter
- Process images at lower resolution

### Low detection rate
- Lower `conf_threshold` (e.g., 0.15)
- Use a larger model (yolov8m-seg or yolov8l-seg)

