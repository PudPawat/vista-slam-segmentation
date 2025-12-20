# YOLO-World Segmentation

**Better alternative to YOLO+CLIP** for object segmentation with attribute extraction.

## What is YOLO-World?

YOLO-World is an advanced model from Ultralytics that combines:
- **YOLO's** real-time object detection
- **CLIP's** open-vocabulary understanding
- **Built-in** vision-language fusion

### Advantages over YOLO+CLIP:

1. **Better Integration**: YOLO-World is specifically designed for vision-language tasks
2. **Open-Vocabulary**: Can detect objects based on text descriptions (e.g., "black table", "large chair")
3. **Better Accuracy**: More accurate attribute extraction than separate YOLO+CLIP
4. **Faster**: Optimized architecture for vision-language tasks
5. **Custom Classes**: Define custom object classes at runtime

## Installation

```bash
# YOLO-World is included in Ultralytics
pip install ultralytics

# CLIP (for attribute extraction fallback)
pip install git+https://github.com/openai/CLIP.git
```

## Quick Start

### Basic Usage

```bash
# Test on image
python test_yolo_world.py image.jpg --output output.jpg

# Test on video
python test_yolo_world.py video.mp4 --output output.mp4
```

### With Custom Classes (YOLO-World Feature)

```bash
# Detect specific objects by description
python test_yolo_world.py image.jpg \
    --custom_classes "black table" "large chair" "wooden desk" \
    --output output.jpg
```

## Python API

```python
from vista_slam.yolo_world_segmentation import create_yolo_world_segmentation
import cv2

# Initialize
segmenter = create_yolo_world_segmentation(
    model_size="m",  # n, s, m, l, x
    device="cuda"
)

# Load image
image = cv2.imread("image.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Segment with custom classes (YOLO-World feature)
objects = segmenter.segment_with_attributes(
    image_rgb,
    extract_attributes=True,
    custom_classes=["black table", "large chair", "wooden desk"]
)

# Process results
for obj in objects:
    print(f"Description: {obj['description']}")
    print(f"Color: {obj['attributes']['color']}")
    print(f"Size: {obj['attributes']['size']}")
    print(f"Material: {obj['attributes']['material']}")
```

## Available Models

### YOLO-World Models (Recommended)

- `yolo11n-world-seg.pt` - Nano (~6MB, fastest)
- `yolo11s-world-seg.pt` - Small (~22MB, fast)
- `yolo11m-world-seg.pt` - Medium (~52MB, **recommended**)
- `yolo11l-world-seg.pt` - Large (~88MB, more accurate)
- `yolo11x-world-seg.pt` - Extra Large (~136MB, most accurate)

**Note**: If YOLO-World models are not available, it automatically falls back to YOLOv8-seg models.

## Features

### 1. Open-Vocabulary Detection

Detect objects based on natural language descriptions:

```python
# Detect "black tables" and "large chairs"
objects = segmenter.segment_with_attributes(
    image_rgb,
    custom_classes=["black table", "large chair", "wooden desk"]
)
```

### 2. Attribute Extraction

Automatically extracts:
- **Color**: black, white, red, blue, etc.
- **Size**: tiny, small, medium, large, huge, enormous
- **Material**: wood, metal, plastic, glass, etc.

### 3. Natural Language Descriptions

Generates descriptions like:
- "Large black wooden table"
- "Small white plastic chair"
- "Medium gray metallic refrigerator"

## Comparison

| Feature | YOLO+CLIP | YOLO-World |
|---------|-----------|------------|
| Open-Vocabulary | ✓ | ✓✓ (Better) |
| Custom Classes | ✗ | ✓ |
| Attribute Accuracy | Good | Better |
| Speed | Medium | Fast |
| Integration | Separate | Built-in |

## Use Cases

1. **Custom Object Detection**: "Find all black tables in the scene"
2. **Attribute-based Search**: "Detect large wooden furniture"
3. **Scene Understanding**: Understand object properties automatically
4. **Product Cataloging**: Extract product attributes

## Examples

### Example 1: Custom Object Detection

```python
# Find specific objects by description
objects = segmenter.segment_with_attributes(
    image_rgb,
    custom_classes=[
        "black dining table",
        "large leather couch",
        "wooden bookshelf",
        "white refrigerator"
    ]
)
```

### Example 2: Attribute Extraction

```python
# Extract all attributes
objects = segmenter.segment_with_attributes(
    image_rgb,
    extract_attributes=True
)

# Filter by attributes
black_objects = [obj for obj in objects 
                if obj['attributes']['color'] == 'black']

large_objects = [obj for obj in objects 
                 if obj['attributes']['size'] in ['large', 'huge', 'enormous']]
```

## Performance

- **Speed**: Similar to YOLOv8 (real-time capable)
- **Accuracy**: Better than YOLO+CLIP for attribute extraction
- **Memory**: ~2-4GB GPU (depending on model size)

## Tips

1. **Model Size**: Use `m` (medium) for best balance of speed and accuracy
2. **Custom Classes**: Use specific descriptions for better results ("black table" vs "table")
3. **Confidence**: Lower threshold (0.2-0.25) for more detections
4. **Attributes**: Can be skipped (`--no_attributes`) for faster processing

## Migration from YOLO+CLIP

If you're using the old `attribute_segmentation.py`:

```python
# Old (YOLO+CLIP)
from vista_slam.attribute_segmentation import create_attribute_segmentation
segmenter = create_attribute_segmentation()

# New (YOLO-World) - Better!
from vista_slam.yolo_world_segmentation import create_yolo_world_segmentation
segmenter = create_yolo_world_segmentation()
```

The API is similar, but YOLO-World provides:
- Better accuracy
- Custom class support
- Better integration

## Troubleshooting

### YOLO-World model not found

If you see "Warning: YOLO-World model not available", it will automatically fall back to YOLOv8-seg. This is fine - you'll still get segmentation, just without the open-vocabulary features.

### Custom classes not working

Custom classes only work with YOLO-World models. If you're using the fallback (YOLOv8), custom classes will be ignored.

### Attribute extraction slow

Use `--no_attributes` to skip attribute extraction for faster processing.

## Citation

If you use YOLO-World, please cite:
- **YOLO-World**: Ultralytics YOLO-World
- **YOLO**: Ultralytics YOLOv8/YOLOv11

