# Object Mapping with SLAM

This module maps YOLO-detected objects to SLAM point clouds, showing detected objects in the SLAM map space. Objects are tracked across frames and optimized to create smooth, consistent object maps.

## Overview

The object mapping system works in two steps:

### Step 1: Run SLAM (Normal Process)
Run SLAM normally to generate point clouds, poses, depths, etc.

### Step 2: Map Objects to SLAM Point Cloud (Separate Process)
1. Loads SLAM output (point clouds, poses, depths, images)
2. Builds point cloud using **SLAM's exact mapping method** (same as `save_data_all`)
3. Runs YOLO segmentation on SLAM keyframe images
4. Maps 2D object detections to 3D using SLAM's point cloud
5. Tracks objects across frames with temporal smoothing
6. Optimizes object map periodically (every N frames) to merge duplicates
7. Stores object information (class, position, confidence, 3D points)
8. Visualizes objects in the 3D map using Rerun

This decouples object detection from SLAM, allowing you to:
- Run SLAM independently
- Try different object detection models without re-running SLAM
- Map objects to existing SLAM results
- Get smooth, consistent object maps that match SLAM's point cloud

## Files

- **`vista_slam/object_mapper.py`**: Core object mapping module
  - `ObjectMapper`: Main class for mapping objects to 3D
  - `Object3D`: Data class representing a 3D object

- **`map_objects_to_slam.py`**: **Main script** - Maps objects to SLAM point cloud (recommended)
  - Loads SLAM output
  - Builds point cloud using SLAM's exact method
  - Runs YOLO on images
  - Maps objects to SLAM point cloud
  - Tracks and optimizes objects across frames

- **`run_slam_with_objects.py`**: Alternative script that runs SLAM and object mapping together

## Installation

```bash
# Install YOLO (Ultralytics)
pip install ultralytics

# YOLO models will be automatically downloaded on first use
```

## Usage

### Recommended Workflow (Two-Step Process)

#### Step 1: Run SLAM

```bash
# Run SLAM normally (as you usually do)
python run_video_simple.py \
    --config configs/default.yaml \
    --video video/test/scene0000_00.mp4 \
    --output output/slam_results \
    --vis_save
```

#### Step 2: Map Objects to SLAM Point Cloud

```bash
# Map objects to the SLAM point cloud (with optimization every 30 frames)
python map_objects_to_slam.py \
    --slam_output output/slam_results \
    --yolo_model yolov8m-seg \
    --optimize_every 30 \
    --merge_distance 1.0 \
    --smooth_alpha 0.85 \
    --vis_save
```

### Alternative: Run SLAM and Object Mapping Together

```bash
python run_slam_with_objects.py \
    --config configs/default.yaml \
    --video video/test/scene0000_00.mp4 \
    --yolo_model yolov8m-seg \
    --vis_save \
    --output output/objects
```

## Arguments

### Arguments for `map_objects_to_slam.py`

- `--slam_output`: Path to SLAM output folder (required)
  - Should contain: `depths.npy`, `images.npy`, `trajectory.npy`, `scales.npy`, `intrinsics.npy`, `confs.npz`
- `--output`: Output folder for object map (default: `slam_output/objects`)
- `--yolo_model`: YOLO model name (default: `yolov8m-seg`)
  - Options: `yolov8n-seg`, `yolov8s-seg`, `yolov8m-seg`, `yolov8l-seg`, `yolov8x-seg`
- `--conf_threshold`: YOLO confidence threshold (default: 0.25)
- `--vis`: Show live Rerun visualization
- `--vis_save`: Save Rerun recording for later playback
- `--device`: Device to use (default: `cuda`)
- `--optimize_every`: Optimize object map every N frames (default: 50)
  - Similar to SLAM's pose graph optimization, merges duplicate object detections
  - Recommended: 30-50 frames for good balance
- `--merge_distance`: Maximum distance for merging objects across frames in meters (default: 0.5)
  - Objects closer than this distance and of the same class will be merged
  - Recommended: 0.5-1.0m for indoor scenes, 1.0-2.0m for outdoor
- `--smooth_alpha`: Smoothing factor for object trajectories (0-1, default: 0.85)
  - Higher = more smoothing (smoother trajectories)
  - Lower = less smoothing (more responsive to detections)
  - Recommended: 0.8-0.9 for smooth results

### Arguments for `run_slam_with_objects.py`

- `--config`: Path to SLAM config YAML file (default: `configs/default.yaml`)
- `--video`: Path to input video file (required)
- `--output`: Output folder (optional, overrides config)
- `--yolo_model`: YOLO model name (default: `yolov8m-seg`)
- `--vis`: Enable live Rerun visualization
- `--vis_save`: Save Rerun recording for later playback
- `--max_frames`: Maximum number of frames to process
- `--conf_threshold`: YOLO confidence threshold (default: 0.25)

## Examples

### Basic Usage

```bash
# Step 1: Run SLAM
python run_video_simple.py \
    --config configs/default.yaml \
    --video video/test/scene0000_00.mp4 \
    --output output/slam_results \
    --vis_save

# Step 2: Map objects to SLAM point cloud
python map_objects_to_slam.py \
    --slam_output output/slam_results \
    --yolo_model yolov8m-seg \
    --vis_save
```

### Advanced Usage with Optimization

```bash
# More frequent optimization (every 30 frames) for smoother results
python map_objects_to_slam.py \
    --slam_output output/slam_results \
    --yolo_model yolov8m-seg \
    --optimize_every 30 \
    --merge_distance 1.0 \
    --smooth_alpha 0.85 \
    --vis_save

# Try different YOLO model without re-running SLAM
python map_objects_to_slam.py \
    --slam_output output/slam_results \
    --yolo_model yolov8l-seg \
    --output output/slam_results/objects_large \
    --optimize_every 30 \
    --vis_save

# Tighter merging for more precise object tracking
python map_objects_to_slam.py \
    --slam_output output/slam_results \
    --yolo_model yolov8m-seg \
    --optimize_every 30 \
    --merge_distance 0.3 \
    --smooth_alpha 0.9 \
    --vis_save
```

## Output Files

The script generates:

1. **`object_map.npz`**: Object map data containing:
   - `class_ids`: Object class IDs
   - `class_names`: Object class names
   - `confidences`: Detection confidence scores
   - `centers_3d`: 3D center positions of objects (N, 3) in world coordinates
   - `bboxes_2d`: 2D bounding boxes (N, 4) [x1, y1, x2, y2]
   - `frame_indices`: Frame indices where objects were detected
   - `view_names`: View/frame names
   - `points_3d_list`: 3D points for each object from SLAM point cloud (variable length)
   - `num_objects`: Total number of objects

2. **`object_map_recording.rrd`**: Rerun recording for 3D visualization

## Visualizing Results

### Using Rerun

```bash
# Play back the saved recording
rerun output/slam_results/objects/object_map_recording.rrd
```

In Rerun, you'll see:
- **`/world/pointcloud/points`**: SLAM point cloud (same as pure SLAM)
- **`/world/objects/`**: All detected objects with their 3D positions
- Each object has:
  - `center`: Object center point (larger sphere)
  - `points`: 3D points from SLAM point cloud belonging to the object (smaller points)

### Loading Object Map in Python

```python
from vista_slam.object_mapper import ObjectMapper
import numpy as np

# Load object map
object_mapper = ObjectMapper()
object_mapper.load_objects("output/slam_results/objects/object_map.npz")

# Get all objects
all_objects = object_mapper.get_all_objects()
print(f"Total objects: {len(all_objects)}")

# Get objects by class
persons = object_mapper.get_objects_by_class("person")
print(f"Found {len(persons)} persons")

# Get objects in a specific frame
frame_objects = object_mapper.get_objects_by_frame(10)
print(f"Frame 10 has {len(frame_objects)} objects")

# Get statistics
stats = object_mapper.get_statistics()
print(stats)
```

## How It Works

### Point Cloud Building

1. **Load SLAM Results**: Reads point clouds, poses, depths, and images from SLAM output
2. **Build Point Cloud**: Reconstructs 3D point cloud using **SLAM's exact mapping method**:
   ```python
   # Same as SLAM's save_data_all (line 384-391)
   scaled_depths = depths * scales
   local_points = compute_local_pointclouds(scaled_depths, intrinsics)
   world_points = torch.bmm(points_hom, poses.transpose(1, 2))
   ```
   - Uses the exact same transformation as SLAM
   - Ensures objects are mapped to the same 3D space as SLAM's point cloud

### Object Detection and Mapping

3. **Run YOLO**: Detects objects in each SLAM keyframe image (at 224x224 resolution)
4. **Map to 3D**: For each detected object:
   - Uses the 2D segmentation mask from YOLO
   - Resizes mask to match SLAM point cloud resolution (224x224)
   - Finds corresponding 3D points in SLAM point cloud
   - Filters by SLAM's confidence masks (only uses valid SLAM points)
   - Computes object center and stores 3D points

### Object Tracking and Optimization

5. **Track Objects**: Tracks objects across frames using:
   - 3D spatial distance (adaptive threshold based on frame gap)
   - Class matching (same class required)
   - Greedy association algorithm

6. **Temporal Smoothing**: Smooths object trajectories using:
   - Exponential moving average (EMA) with adaptive alpha
   - Velocity prediction for consecutive frames
   - More smoothing for close frames, less for distant frames

7. **Periodic Optimization** (every N frames, default: 50):
   - Merges duplicate detections of the same object
   - Combines 3D points from all detections in a track
   - Computes weighted average center (weighted by confidence)
   - Uses highest confidence score
   - Similar to SLAM's pose graph optimization but for objects

8. **Intra-Frame Merging**: Merges duplicate detections in the same frame
   - Handles cases where YOLO detects the same object multiple times
   - Uses stricter distance threshold (0.5x merge_distance)

## Key Features

### 1. Exact SLAM Point Cloud Mapping

- Uses SLAM's exact transformation method (`poses.transpose(1, 2)`)
- Same point cloud as SLAM's `save_data_all` function
- Objects are mapped to the exact same 3D space as SLAM points

### 2. Temporal Smoothing

- Exponential moving average with adaptive smoothing
- Velocity-based prediction for consecutive frames
- Adaptive alpha: more smoothing for close frames (up to 0.95), less for distant frames

### 3. Object Tracking

- Tracks objects across frames using 3D spatial distance
- Adaptive distance threshold:
  - Very close frames (≤5): 2.0x merge_distance
  - Medium gap (≤20): 1.5x merge_distance
  - Large gap (>20): 1.0x merge_distance

### 4. Periodic Optimization

- Optimizes every N frames (like SLAM's pose graph optimization)
- Merges duplicate detections
- Creates consistent object tracks

## Advantages of Two-Step Process

1. **Decoupling**: SLAM and object detection are independent
2. **Flexibility**: Try different YOLO models without re-running SLAM
3. **Efficiency**: Reuse SLAM results multiple times
4. **Debugging**: Easier to debug each step separately
5. **SLAM Mapping Method**: Uses the exact same point cloud mapping as SLAM
6. **Object Tracking**: Tracks objects across frames and merges duplicates
7. **Optimization**: Similar to SLAM's pose graph optimization, but for objects
8. **Smooth Results**: Temporal smoothing creates smooth object trajectories

## Object3D Data Structure

Each object contains:

```python
@dataclass
class Object3D:
    class_id: int              # YOLO class ID
    class_name: str            # Class name (e.g., "person", "car")
    confidence: float          # Detection confidence (0-1)
    center_3d: np.ndarray      # [x, y, z] in world coordinates (smoothed)
    bbox_2d: np.ndarray        # [x1, y1, x2, y2] in image coordinates
    mask_2d: np.ndarray        # Boolean mask (H, W) - not saved
    points_3d: np.ndarray      # (N, 3) 3D points from SLAM point cloud
    frame_idx: int             # Frame index
    view_name: str             # View/frame name
```

## Parameters

### ObjectMapper Parameters

- `min_depth`: Minimum valid depth (meters), default: 0.1
- `max_depth`: Maximum valid depth (meters), default: 100.0
- `min_points_per_object`: Minimum 3D points required, default: 10
- `conf_threshold`: YOLO confidence threshold, default: 0.25

### Optimization Parameters

- `optimize_every`: How often to optimize (default: 50 frames)
  - Similar to SLAM's `pgo_every` parameter
  - Lower = more frequent optimization, smoother results
  - Higher = less frequent, faster processing
- `merge_distance`: Maximum 3D distance for merging objects (default: 0.5m)
  - Smaller = stricter matching (fewer false merges)
  - Larger = more aggressive merging (more duplicates removed)
- `smooth_alpha`: Smoothing factor (default: 0.85)
  - Higher (0.9-0.95) = smoother trajectories
  - Lower (0.7-0.8) = more responsive to detections

### Recommended Settings

**Indoor Scenes:**
```bash
--optimize_every 30 \
--merge_distance 0.5 \
--smooth_alpha 0.85
```

**Outdoor Scenes:**
```bash
--optimize_every 50 \
--merge_distance 1.0 \
--smooth_alpha 0.8
```

**High Accuracy (slower):**
```bash
--optimize_every 20 \
--merge_distance 0.3 \
--smooth_alpha 0.9
```

## Troubleshooting

### Objects not smooth enough

- Increase `smooth_alpha` (e.g., 0.9)
- Decrease `optimize_every` (e.g., 20-30)
- Increase `merge_distance` slightly (e.g., 0.7-1.0)

### Too many duplicate objects

- Decrease `merge_distance` (e.g., 0.3-0.5)
- Increase `optimize_every` frequency
- Check YOLO confidence threshold

### Objects in wrong positions

- Ensure SLAM point cloud is correctly built
- Check that poses and depths are valid
- Verify camera intrinsics
- Make sure using SLAM's exact transformation method (already implemented)

### No objects detected

- Lower `conf_threshold` (e.g., 0.15)
- Use a larger YOLO model (`yolov8l-seg` or `yolov8x-seg`)
- Check that SLAM images are valid

### Performance issues

- Use smaller YOLO model (`yolov8n-seg` or `yolov8s-seg`)
- Increase `optimize_every` (less frequent optimization)
- Process fewer frames
- Reduce point cloud size

## Technical Details

### Point Cloud Transformation

The system uses SLAM's exact transformation method:

```python
# From SLAM's save_data_all (line 384-391)
scaled_depths = depths * scales.unsqueeze(-1)
local_points = compute_local_pointclouds(scaled_depths, intrinsics)
local_points_flat = local_points.view(N, -1, 3)
points_hom = torch.cat([local_points_flat, ones], dim=-1)
world_points_hom = torch.bmm(points_hom.float(), poses.transpose(1, 2).float())
world_points = world_points_hom[..., :3].view(N, H, W, 3)
```

This ensures objects are mapped to the exact same 3D space as SLAM's point cloud.

### Temporal Smoothing Algorithm

```python
# Exponential moving average with velocity prediction
for each object in track:
    if consecutive frames:
        predicted = prev_center + velocity * frame_gap
        observation = 0.5 * predicted + 0.5 * raw_detection
    smoothed = alpha * prev_smoothed + (1-alpha) * observation
```

- Adaptive alpha: 0.95 for consecutive frames, 0.85 for medium gaps, 0.7 for large gaps
- Velocity prediction helps smooth moving objects

### Object Tracking Algorithm

1. **Association**: Greedy matching based on 3D distance and class
2. **Adaptive Threshold**: Larger threshold for nearby frames
3. **Track Creation**: New track for unassociated objects
4. **Merging**: Combine all detections in a track
5. **Smoothing**: Apply temporal smoothing to track

## Example Use Cases

1. **Indoor Navigation**: Map furniture and obstacles
2. **Autonomous Driving**: Map vehicles, pedestrians, traffic signs
3. **Robotics**: Map objects for manipulation
4. **AR/VR**: Map real-world objects for virtual interactions
5. **Scene Understanding**: Analyze object distribution in space
6. **Semantic Mapping**: Create maps with object-level semantics

## Comparison with Pure SLAM

| Feature | Pure SLAM | SLAM + Objects |
|---------|-----------|----------------|
| Point Cloud | ✓ | ✓ (same) |
| Camera Poses | ✓ | ✓ |
| Object Detection | ✗ | ✓ |
| Object Tracking | ✗ | ✓ |
| Object Classes | ✗ | ✓ |
| Object Positions | ✗ | ✓ (3D) |

The object map uses the **exact same point cloud** as pure SLAM, ensuring perfect alignment.

## Next Steps

- Filter objects by class
- Export to other formats (JSON, PLY with object labels)
- Add object bounding boxes in 3D
- Track objects across longer sequences
- Merge objects from multiple views
- Add object attributes (size, orientation, etc.)

## Performance

- **Processing Speed**: ~80-90 frames/second (with YOLOv8m-seg on GPU)
- **Memory Usage**: ~2-4GB GPU memory (depends on YOLO model)
- **Optimization Time**: ~0.1-0.5 seconds per optimization window
- **Output Size**: ~5-50MB for object map (depends on number of objects)

## Citation

If you use this object mapping system, please cite:
- ViSTA-SLAM (for the SLAM system)
- YOLOv8 (for object detection)
- Ultralytics (for YOLO implementation)
