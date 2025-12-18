# YOLO Model Comparison Guide

## Quick Recommendations

### For Best Balance (Recommended)
- **`yolov8m-seg`** - Medium model, good accuracy and speed balance **[CURRENT DEFAULT]**
- **`yolov11m-seg`** - Newer version, better accuracy than v8m with similar speed

### For Maximum Accuracy
- **`yolov8l-seg`** - Large model, high accuracy (~88MB)
- **`yolov8x-seg`** - Extra Large, highest accuracy (~136MB)
- **`yolov11l-seg`** or **`yolov11x-seg`** - Newer versions with better accuracy

### For Speed (Real-time)
- **`yolov8n-seg`** - Nano, fastest (~6MB)
- **`yolov8s-seg`** - Small, fast (~22MB)

## Model Size and Performance

| Model | Size | Speed | Accuracy | Use Case |
|-------|------|-------|----------|----------|
| yolov8n-seg | ~6MB | Fastest | Lower | Real-time, edge devices |
| yolov8s-seg | ~22MB | Fast | Moderate | Balanced real-time |
| **yolov8m-seg** | **~52MB** | **Medium** | **Good** | **General use [DEFAULT]** |
| yolov8l-seg | ~88MB | Slower | High | High accuracy needed |
| yolov8x-seg | ~136MB | Slowest | Highest | Maximum accuracy |

## YOLOv11 Models (Newer, Better)

YOLOv11 models offer improved accuracy over YOLOv8 with similar or better speed:

- `yolov11n-seg` - Improved nano
- `yolov11s-seg` - Improved small
- **`yolov11m-seg`** - **Improved medium (recommended upgrade)**
- `yolov11l-seg` - Improved large
- `yolov11x-seg` - Improved extra large

## How to Use Different Models

### In Code
```python
from vista_slam.yolo_segmentation import create_yolo_segmentation

# Use medium model (default)
yolo = create_yolo_segmentation(model_name="yolov8m-seg")

# Use large model for better accuracy
yolo = create_yolo_segmentation(model_name="yolov8l-seg")

# Use YOLOv11 medium (recommended)
yolo = create_yolo_segmentation(model_name="yolov11m-seg")
```

### In Test Scripts
```bash
# Use medium model (default)
python test_yolo_segmentation.py --video video.mp4

# Use large model for better accuracy
python test_yolo_segmentation.py --video video.mp4 --model yolov8l-seg

# Use YOLOv11 medium
python test_yolo_segmentation.py --video video.mp4 --model yolov11m-seg
```

## Performance Tips

1. **Start with `yolov8m-seg`** - Good balance for most use cases
2. **Upgrade to `yolov11m-seg`** - Better accuracy with similar speed
3. **Use `yolov8l-seg` or `yolov11l-seg`** - If you need higher accuracy
4. **Use `yolov8n-seg`** - Only if speed is critical and accuracy can be lower

## Memory Requirements

- **yolov8n-seg**: ~2GB GPU memory
- **yolov8s-seg**: ~3GB GPU memory
- **yolov8m-seg**: ~4GB GPU memory
- **yolov8l-seg**: ~6GB GPU memory
- **yolov8x-seg**: ~8GB GPU memory

If you get CUDA out of memory errors, use a smaller model or reduce image resolution.

