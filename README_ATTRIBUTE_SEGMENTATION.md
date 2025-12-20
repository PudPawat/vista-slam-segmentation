# Attribute Segmentation with CLIP + YOLO

This module segments objects and extracts rich attributes like **color**, **size**, **material**, etc., using CLIP (Contrastive Language-Image Pre-training) combined with YOLO segmentation.

## Features

- **Object Segmentation**: Uses YOLO for accurate instance segmentation
- **Attribute Extraction**: Uses CLIP to extract:
  - **Color**: black, white, red, blue, green, yellow, etc.
  - **Size**: tiny, small, medium, large, huge, enormous
  - **Material**: wood, metal, plastic, glass, fabric, leather, etc.
- **Natural Language Descriptions**: Generates descriptions like "Large black wooden table"
- **Standalone**: No SLAM integration required - runs independently

## Installation

```bash
# Install YOLO (Ultralytics)
pip install ultralytics

# Install CLIP
pip install git+https://github.com/openai/CLIP.git

# Or using pip (if available)
pip install clip-by-openai
```

## Quick Start

### Single Image

```bash
# Test on an image
python test_attribute_segmentation.py image.jpg --output output.jpg

# With custom models
python test_attribute_segmentation.py image.jpg \
    --yolo_model yolov8l-seg \
    --clip_model ViT-L/14 \
    --output output.jpg
```

### Video

```bash
# Process video
python test_attribute_segmentation.py video.mp4 --output output.mp4

# Process every 5th frame (faster)
python test_attribute_segmentation.py video.mp4 \
    --output output.mp4 \
    --frame_skip 5

# Skip attribute extraction (faster, only segmentation)
python test_attribute_segmentation.py video.mp4 \
    --output output.mp4 \
    --no_attributes
```

## Python API

### Basic Usage

```python
from vista_slam.attribute_segmentation import create_attribute_segmentation
import cv2

# Initialize
segmenter = create_attribute_segmentation(
    yolo_model="yolov8m-seg",
    clip_model="ViT-B/32",
    device="cuda"
)

# Load image
image = cv2.imread("image.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

# Segment and extract attributes
objects = segmenter.segment_with_attributes(image_rgb, extract_attributes=True)

# Process results
for obj in objects:
    print(f"Object: {obj['class_name']}")
    print(f"Description: {obj['description']}")  # e.g., "Large black wooden table"
    print(f"Color: {obj['attributes']['color']}")
    print(f"Size: {obj['attributes']['size']}")
    print(f"Material: {obj['attributes']['material']}")
    print(f"Confidence: {obj['confidence']}")
    print()

# Visualize
vis_image = segmenter.visualize(image_rgb, objects, show_attributes=True)
cv2.imwrite("output.jpg", cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
```

### Advanced Usage

```python
# Extract attributes for specific objects
for obj in objects:
    mask = obj['mask']
    attributes = segmenter.extract_attributes(image_rgb, mask, obj['class_name'])
    
    # Access detailed scores
    color_scores = attributes['color_scores']
    material_scores = attributes['material_scores']
    
    # Get top predictions
    top_colors = sorted(color_scores.items(), key=lambda x: x[1], reverse=True)[:3]
    print(f"Top colors: {top_colors}")
```

## Available Models

### YOLO Models

- `yolov8n-seg` - Nano (~6MB, fastest)
- `yolov8s-seg` - Small (~22MB, fast)
- `yolov8m-seg` - Medium (~52MB, **recommended**, balanced)
- `yolov8l-seg` - Large (~88MB, more accurate)
- `yolov8x-seg` - Extra Large (~136MB, most accurate)

### CLIP Models

- `ViT-B/32` - Base/32 (fastest, **recommended** for most cases)
- `ViT-B/16` - Base/16 (better accuracy, slower)
- `ViT-L/14` - Large/14 (best accuracy, slowest)
- `RN50` - ResNet-50 (alternative architecture)

## Output Format

Each detected object contains:

```python
{
    'mask': np.ndarray,           # (H, W) boolean segmentation mask
    'bbox': [x1, y1, x2, y2],     # Bounding box coordinates
    'class_id': int,               # YOLO class ID
    'class_name': str,             # Class name (e.g., "chair", "table")
    'confidence': float,           # Detection confidence (0-1)
    'attributes': {
        'color': str,              # Detected color (e.g., "black")
        'size': str,               # Detected size (e.g., "large")
        'material': str,           # Detected material (e.g., "wood")
        'relative_size': float,    # Relative size (0-1)
        'color_scores': dict,      # Confidence scores for all colors
        'material_scores': dict    # Confidence scores for all materials
    },
    'description': str             # Natural language description
                                    # e.g., "Large black wooden table"
}
```

## Attribute Vocabularies

### Colors (20 options)
black, white, red, blue, green, yellow, orange, purple, pink, brown, gray, grey, beige, tan, silver, gold, bronze, wooden, transparent, clear

### Sizes (11 options)
tiny, small, medium, large, huge, enormous, big, little, mini, giant, massive

### Materials (17 options)
wood, wooden, metal, metallic, plastic, glass, fabric, cloth, leather, ceramic, stone, concrete, paper, cardboard, foam, rubber, synthetic

## Performance

### Speed (on GPU, RTX 3090)

- **YOLO only**: ~30-50 FPS (yolov8m-seg)
- **YOLO + CLIP attributes**: ~5-10 FPS (ViT-B/32)
- **YOLO + CLIP attributes (ViT-L/14)**: ~2-5 FPS

### Memory Usage

- **YOLOv8m-seg**: ~2GB GPU
- **CLIP ViT-B/32**: ~1GB GPU
- **Total**: ~3GB GPU

## Use Cases

1. **Object Description**: Generate natural language descriptions of objects
2. **Attribute-based Search**: Find objects by attributes ("find black tables")
3. **Scene Understanding**: Understand object properties in scenes
4. **Product Cataloging**: Extract product attributes automatically
5. **Accessibility**: Describe scenes for visually impaired users

## Examples

### Example 1: Basic Segmentation

```python
from vista_slam.attribute_segmentation import create_attribute_segmentation
import cv2

segmenter = create_attribute_segmentation()
image = cv2.imread("room.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

objects = segmenter.segment_with_attributes(image_rgb)

for obj in objects:
    print(f"{obj['description']} - Confidence: {obj['confidence']:.2f}")
```

**Output:**
```
Large black wooden table - Confidence: 0.89
Small white plastic chair - Confidence: 0.92
Medium gray metallic refrigerator - Confidence: 0.85
```

### Example 2: Filter by Attributes

```python
# Find all black objects
black_objects = [obj for obj in objects 
                if obj['attributes']['color'] == 'black']

# Find all large objects
large_objects = [obj for obj in objects 
                 if obj['attributes']['size'] in ['large', 'huge', 'enormous']]

# Find wooden furniture
wooden_furniture = [obj for obj in objects 
                   if obj['attributes']['material'] == 'wood' 
                   and obj['class_name'] in ['chair', 'table', 'desk']]
```

### Example 3: Video Processing

```python
import cv2

cap = cv2.VideoCapture("video.mp4")
segmenter = create_attribute_segmentation()

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    objects = segmenter.segment_with_attributes(frame_rgb)
    
    # Process objects...
    for obj in objects:
        print(f"Frame {frame_count}: {obj['description']}")
    
    frame_count += 1
```

## Tips

1. **Speed vs Accuracy**:
   - Fast: Use `yolov8n-seg` + `ViT-B/32` + `--no_attributes`
   - Balanced: Use `yolov8m-seg` + `ViT-B/32` (recommended)
   - Best: Use `yolov8l-seg` + `ViT-L/14`

2. **Attribute Extraction**:
   - Skip attributes (`--no_attributes`) for 5-10x speedup
   - Attributes are most useful for detailed analysis

3. **Video Processing**:
   - Use `--frame_skip N` to process every Nth frame
   - Use `--max_frames N` to limit processing

4. **Confidence Threshold**:
   - Lower (0.15-0.25): More detections, more false positives
   - Higher (0.4-0.5): Fewer detections, more accurate

## Limitations

1. **CLIP Limitations**:
   - Color detection works best on solid colors
   - Material detection may be less accurate for complex textures
   - Size is based on bounding box area, not 3D size

2. **Performance**:
   - Attribute extraction is slower (CLIP inference)
   - Best performance on GPU

3. **Accuracy**:
   - Attributes are probabilistic (CLIP scores)
   - May need thresholding for production use

## Comparison with Other Approaches

| Approach | Segmentation | Attributes | Speed | Accuracy |
|----------|--------------|------------|-------|----------|
| **YOLO only** | ✓ | ✗ | Fast | Good |
| **YOLO + CLIP** (this) | ✓ | ✓ | Medium | Good |
| **LISA** | ✓ | ✓ | Slow | Excellent |
| **Grounded SAM** | ✓ | Partial | Medium | Good |

## Future Improvements

- [ ] Add more attributes (shape, texture, condition)
- [ ] Support for custom attribute vocabularies
- [ ] Batch processing for multiple images
- [ ] Integration with SLAM for 3D attributes
- [ ] Real-time video processing optimization

## Citation

If you use this module, please cite:
- **YOLO**: Ultralytics YOLOv8
- **CLIP**: OpenAI CLIP (Radford et al., 2021)

