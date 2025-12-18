# ViSTA-SLAM: Video Processing Guide

This guide explains how to run ViSTA-SLAM on video files and visualize the results.

## Table of Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Running Videos](#running-videos)
- [Visualization](#visualization)
- [Output Files](#output-files)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

## Overview

ViSTA-SLAM is a real-time monocular dense SLAM pipeline that can process video files to generate:
- Camera trajectory (poses)
- Dense 3D point clouds
- Depth maps
- Keyframe images
- View graph (connections between keyframes)

## Requirements

### System Requirements
- **Python**: 3.11 or 3.12 (Python 3.13 has compatibility issues with open3d)
- **CUDA**: Required for GPU acceleration (xformers requires CUDA)
- **GPU**: Recommended for faster processing

### Dependencies
- PyTorch (with CUDA support)
- xformers (for memory-efficient attention)
- rerun-sdk (for visualization)
- Other dependencies listed in `requirements.txt`

## Quick Start

### 1. Basic Video Processing

Process a video file with default settings:

```bash
cd vista-slam
python run_video_simple.py --config configs/default.yaml --video video/test/scene0000_00.mp4
```

### 2. With Real-time Visualization

View the SLAM process in real-time using Rerun:

```bash
python run_video_simple.py --config configs/default.yaml --video video/test/scene0000_00.mp4 --vis
```

### 3. Save Visualization Recording

Save a visualization recording for later replay:

```bash
python run_video_simple.py --config configs/default.yaml --video video/test/scene0000_00.mp4 --vis_save
```

## Running Videos

### Command Syntax

```bash
python run_video_simple.py --config <config_file> --video <video_path> [options]
```

### Required Arguments

- `--config`: Path to YAML configuration file (e.g., `configs/default.yaml`)
- `--video`: Path to input video file (e.g., `video/test/scene0000_00.mp4`)

### Optional Arguments

- `--vis`: Enable real-time visualization (opens Rerun viewer)
- `--vis_save`: Save visualization recording to `.rrd` file
- `--output <path>`: Specify custom output folder (default: `output/test`)
- `--max_frames <N>`: Limit number of frames to process
- `--verbose`: Enable verbose logging

### Examples

**Process video with custom output folder:**
```bash
python run_video_simple.py \
    --config configs/default.yaml \
    --video video/test/scene0000_00.mp4 \
    --output output/my_results
```

**Process only first 100 frames:**
```bash
python run_video_simple.py \
    --config configs/default.yaml \
    --video video/test/scene0000_00.mp4 \
    --max_frames 100
```

**Full example with all options:**
```bash
python run_video_simple.py \
    --config configs/default.yaml \
    --video video/test/scene0000_00.mp4 \
    --output output/custom_output \
    --vis \
    --vis_save \
    --max_frames 200 \
    --verbose
```

## Visualization

### Method 1: Real-time Visualization (Rerun) - Recommended

**During Processing:**
```bash
python run_video_simple.py --config configs/default.yaml --video video/test/scene0000_00.mp4 --vis
```

This opens a Rerun viewer showing:
- 3D point clouds
- Camera poses and trajectory
- Keyframe images
- Real-time updates as processing progresses

**Replay Saved Recording:**
```bash
# First, save a recording
python run_video_simple.py --config configs/default.yaml --video video/test/scene0000_00.mp4 --vis_save

# Then replay it
rerun output/test/rerun_recording.rrd
```

### Method 2: Post-processing Visualization

**Step 1: Create PLY file from results**
```bash
python scripts/create_ply_from_results.py output/test
```

**Step 2: Visualize with Open3D** (requires Python 3.11 or 3.12)
```bash
python scripts/vis_slam_results.py output/test
```

This shows:
- Point cloud
- Camera frustums
- Camera trajectory (blue line)
- View graph edges (blue = neighbors, orange = loop closures)

**Controls:**
- Mouse: Rotate/pan/zoom
- Space: Save screenshot

**Note:** If you're using Python 3.13, open3d is not compatible. Use Rerun visualization instead (Method 1).

### Method 3: Simple Matplotlib Viewer

For quick visualization without open3d:

```bash
# View with 10% of points (faster)
python scripts/vis_ply_simple.py output/test/pointcloud.ply --downsample 0.1

# View all points (slower)
python scripts/vis_ply_simple.py output/test/pointcloud.ply
```

## Output Files

After processing, results are saved in the output folder (default: `output/test/`):

### Core Output Files

- **`trajectory.npy`**: Camera poses (N×4×4 transformation matrices)
- **`depths.npy`**: Depth maps for each keyframe (N×H×W)
- **`images.npy`**: Keyframe RGB images (N×H×W×3)
- **`intrinsics.npy`**: Camera intrinsic parameters (N×3×3)
- **`scales.npy`**: Scale factors for each keyframe (N×1)
- **`confs.npz`**: Confidence maps and threshold
- **`view_graph.npz`**: View graph (connections between keyframes)

### Optional Files

- **`pointcloud.ply`**: 3D point cloud (created by `create_ply_from_results.py`)
- **`rerun_recording.rrd`**: Visualization recording (if `--vis_save` was used)

### Loading Results in Python

```python
import numpy as np

# Load camera trajectory
poses = np.load('output/test/trajectory.npy')  # Shape: (N, 4, 4)

# Load depth maps
depths = np.load('output/test/depths.npy')  # Shape: (N, H, W)

# Load images
images = np.load('output/test/images.npy')  # Shape: (N, H, W, 3)

# Load view graph
view_graph = np.load('output/test/view_graph.npz', allow_pickle=True)
graph = view_graph['view_graph'].item()  # Dictionary: {view_id: [neighbor_ids]}
```

## Configuration

The configuration file (`configs/default.yaml`) contains important parameters:

### Key Parameters

- **`device`**: `"cuda"` or `"cpu"` (CUDA recommended)
- **`max_view_num`**: Maximum number of keyframes (default: 400)
- **`keyframe_detection`**: `"flow"` or `"stride"` (default: `"flow_stride"`)
- **`flow_thres`**: Threshold for flow-based keyframe detection (default: 5.0)
- **`pgo_every`**: Pose graph optimization frequency (default: 500)
- **`output_dir`**: Default output directory

### Example Configuration

```yaml
device: "cuda"
max_view_num: 400
keyframe_detection: "flow"
flow_thres: 5.0
pgo_every: 50
output_dir: output/test
```

## Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory
**Error**: `CUDA out of memory`

**Solution**: 
- Reduce `max_view_num` in config
- Process fewer frames with `--max_frames`
- Use smaller video resolution

#### 2. Open3D Import Error (Python 3.13)
**Error**: `undefined symbol: _Py_ZeroStruct`

**Solution**: 
- Use Rerun visualization instead (`--vis` flag)
- Or downgrade to Python 3.11 or 3.12
- The PLY file creation script works without open3d

#### 3. xformers Not Found
**Error**: `No operator found for memory_efficient_attention_forward`

**Solution**:
- Ensure CUDA is available: `python -c "import torch; print(torch.cuda.is_available())"`
- Reinstall xformers: `pip install xformers`
- Check CUDA version compatibility

#### 4. Position Embedding Index Error
**Error**: `scatter gather kernel index out of bounds`

**Solution**: 
- This has been fixed in the codebase
- Ensure you're using the latest version with position clamping

#### 5. Video File Not Found
**Error**: `Could not open video file`

**Solution**:
- Check video path is correct
- Ensure video format is supported (MP4, AVI, etc.)
- Check file permissions

### Performance Tips

1. **Use CUDA**: Processing is much faster on GPU
2. **Adjust keyframe detection**: Lower `flow_thres` for more keyframes (slower but more detailed)
3. **Limit frames**: Use `--max_frames` for testing
4. **Downsample point cloud**: Use `--downsample` in visualization scripts

### Getting Help

- Check the main [README.md](README.md) for installation and setup
- Review configuration files in `configs/`
- Check output logs for detailed error messages

## Example Workflow

Complete workflow from video to visualization:

```bash
# 1. Process video with visualization
python run_video_simple.py \
    --config configs/default.yaml \
    --video video/test/scene0000_00.mp4 \
    --vis_save \
    --output output/my_scene

# 2. Create PLY file for post-processing visualization
python scripts/create_ply_from_results.py output/my_scene

# 3. Visualize results (if using Python 3.11/3.12)
python scripts/vis_slam_results.py output/my_scene

# 4. Or replay Rerun recording
rerun output/my_scene/rerun_recording.rrd
```

## Additional Resources

- Main README: [README.md](README.md)
- Project Website: https://ganlinzhang.xyz/vista-slam/
- Paper: https://arxiv.org/abs/2509.01584
- Interactive 3D Visualization: Available on project website

---

**Note**: This guide focuses on video processing. For live camera input, see the main README for `run_live.py` usage.

