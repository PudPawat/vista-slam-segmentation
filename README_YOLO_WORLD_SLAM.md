# YOLO-World Object Mapping with SLAM

This module maps YOLO-World detected objects (with attributes) to SLAM point clouds. **Better than regular YOLO+CLIP** for attribute extraction.

## Features

- **YOLO-World Integration**: Uses YOLO-World for better open-vocabulary detection
- **Attribute Extraction**: Automatically extracts color, size, material
- **SLAM Point Cloud Mapping**: Maps objects to exact SLAM point cloud
- **Custom Classes**: Support for custom object descriptions (YOLO-World feature)
- **Standalone**: Runs separately after SLAM

## Installation

```bash
# YOLO-World is included in Ultralytics
pip install ultralytics

# CLIP (for attribute extraction fallback)
pip install git+https://github.com/openai/CLIP.git
```

## Usage

### Step 1: Run SLAM

```bash
python run_video_simple.py \
    --config configs/default.yaml \
    --video video/test/scene0000_00.mp4 \
    --output output/slam_results \
    --vis_save
```

### Step 2: Map Objects with YOLO-World

```bash
# Basic usage
python map_objects_to_slam_yolo_world.py \
    --slam_output output/slam_results \
    --output output/slam_results/objects_yolo_world \
    --yolo_model_size m \
    --vis_save
```

### With Custom Classes (YOLO-World Feature)

```bash
# Detect specific objects by description
python map_objects_to_slam_yolo_world.py \
    --slam_output output/slam_results \
    --output output/slam_results/objects_yolo_world \
    --custom_classes "black table" "large chair" "wooden desk" \
    --yolo_model_size m
```

## Arguments

- `--slam_output`: Path to SLAM output folder (required)
- `--output`: Output folder (default: `slam_output/objects_yolo_world`)
- `--yolo_model_size`: Model size - n, s, m, l, x (default: m)
- `--conf_threshold`: YOLO-World confidence threshold (default: 0.25)
- `--custom_classes`: Custom classes for YOLO-World (e.g., "black table" "large chair")
- `--no_attributes`: Skip attribute extraction (faster)
- `--device`: Device to use (cuda or cpu, default: cuda)
- `--vis_save`: Save Rerun visualization recording

## Output

The script generates `object_map.npz` with:

- Standard object data (class_ids, class_names, centers_3d, etc.)
- **Attributes**:
  - `colors`: Detected colors (black, white, red, etc.)
  - `sizes`: Detected sizes (tiny, small, medium, large, etc.)
  - `materials`: Detected materials (wood, metal, plastic, etc.)
  - `relative_sizes`: Relative size (0-1)
  - `descriptions`: Natural language descriptions (e.g., "Large black wooden table")

## Advantages over Regular YOLO+CLIP

1. **Better Attribute Accuracy**: YOLO-World is specifically designed for vision-language tasks
2. **Open-Vocabulary**: Can detect objects based on text descriptions
3. **Custom Classes**: Define custom object classes at runtime
4. **Better Integration**: Built-in vision-language fusion
5. **Faster**: Optimized architecture

## Example Output

```
Object Mapping Statistics:
  Total objects: 320
  Unique frames: 200
  Average confidence: 0.580
  Objects by class:
    chair: 54
    table: 12
    couch: 66
  Objects by color:
    black: 45
    white: 32
    brown: 28
  Objects by size:
    large: 89
    medium: 156
    small: 75
```

## Comparison

| Feature | YOLO+CLIP | YOLO-World |
|---------|-----------|------------|
| Attribute Accuracy | Good | Better |
| Custom Classes | ✗ | ✓ |
| Open-Vocabulary | Partial | Full |
| Speed | Medium | Fast |
| SLAM Integration | ✓ | ✓ |

## Tips

1. **Model Size**: Use `m` (medium) for best balance
2. **Custom Classes**: Use specific descriptions ("black table" vs "table")
3. **Attributes**: Can be skipped with `--no_attributes` for faster processing
4. **Confidence**: Lower threshold (0.2-0.25) for more detections

## Troubleshooting

### YOLO-World model not found

If YOLO-World models aren't available, the code will automatically fall back to YOLOv8-seg. You'll still get segmentation, just without open-vocabulary features.

### Custom classes not working

Custom classes only work with YOLO-World models. If using fallback (YOLOv8), custom classes will be ignored.

### Attribute extraction slow

Use `--no_attributes` to skip attribute extraction for faster processing.

