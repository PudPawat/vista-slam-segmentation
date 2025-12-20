# Batch Video Processing for Object Maps

Automated batch processing script to create virtual object maps from video datasets. Processes videos through SLAM, object detection, and map generation in a single pipeline.

## Overview

The `batch_process_videos.py` script automates the complete pipeline:
1. **SLAM** → Creates 3D point cloud, camera poses, and depth maps
2. **Object Mapping** → Detects objects with YOLO-World and extracts attributes (color, size, material)
3. **Virtual Map Creation** → Groups objects and generates human-readable `.txt` files with statistics

## Quick Start

```bash
cd /home/pawatchun/Desktop/projects/SLAM_/vista-slam

# Process all videos in the dataset
python batch_process_videos.py \
    --dataset_path /home/pawatchun/Desktop/projects/VideoQA/Qwen_playground/dataset/SQA/video
```

## Features

- ✅ **Automated Pipeline**: Runs SLAM → Object Mapping → Virtual Map in sequence
- ✅ **Smart Filtering**: Filter videos by scene IDs from JSON files (e.g., SQA questions)
- ✅ **Resume Capability**: Continue from where you left off
- ✅ **Skip Completed**: Automatically skips already processed steps
- ✅ **Progress Tracking**: Detailed logging and summary reports
- ✅ **Error Handling**: Timeout protection and error recovery

## Arguments

### Required Arguments

- `--dataset_path` (str, required): Path to folder containing video files
  - Supports nested directories
  - Recursively searches for video files

### Optional Arguments

- `--output_base` (str): Base output directory
  - Default: `{dataset_path}_result_objects_map`
  - Example: If dataset is `/path/to/video`, output is `/path/to/video_result_objects_map`

- `--config` (str): SLAM config file path
  - Default: `configs/default.yaml`
  - Must be a valid ViSTA-SLAM configuration file

- `--yolo_model_size` (str): YOLO-World model size
  - Choices: `n`, `s`, `m`, `l`, `x`
  - Default: `m` (medium)
  - Larger models = better accuracy but slower

- `--conf_threshold` (float): YOLO confidence threshold
  - Default: `0.25`
  - Lower = more detections (may include false positives)
  - Higher = fewer detections (may miss objects)

- `--distance_threshold` (float): Distance for grouping objects (meters)
  - Default: `1.0`
  - Objects within this distance are merged into one virtual object
  - Recommended: `0.5-1.0m` for indoor, `1.0-2.0m` for outdoor

- `--skip_slam` (flag): Skip SLAM if results already exist
  - Useful when SLAM is already done and you only need object mapping
  - Checks for `depths.npy` file to determine if SLAM is complete

- `--max_videos` (int): Maximum number of videos to process
  - Useful for testing with a small subset
  - Example: `--max_videos 5` processes only first 5 videos

- `--start_from` (int): Start from video index N (for resuming)
  - Default: `0` (start from beginning)
  - Example: `--start_from 100` resumes from video #101

- `--filter_json` (str): Path to JSON file with scene_ids to filter videos
  - Extracts `scene_id` from questions in JSON
  - Only processes videos matching scene IDs in the JSON
  - Useful for processing only videos referenced in SQA datasets
  - Example: `--filter_json /path/to/questions.json`

## Usage Examples

### Basic Usage - Process All Videos

```bash
python batch_process_videos.py \
    --dataset_path /home/pawatchun/Desktop/projects/VideoQA/Qwen_playground/dataset/SQA/video
```

### Test with First 5 Videos

```bash
python batch_process_videos.py \
    --dataset_path /home/pawatchun/Desktop/projects/VideoQA/Qwen_playground/dataset/SQA/video \
    --max_videos 5
```

### Filter by Scene IDs from JSON

```bash
python batch_process_videos.py \
    --dataset_path /home/pawatchun/Desktop/projects/VideoQA/Qwen_playground/dataset/SQA/video \
    --filter_json /home/pawatchun/Desktop/projects/VideoQA/Qwen_playground/dataset/SQA/sqa_task/balanced/v1_balanced_questions_test_scannetv2.json
```

This will:
1. Load all `scene_id` values from the JSON questions
2. Only process videos whose filenames match those scene IDs
3. Skip all other videos

### Resume from Video 100

```bash
python batch_process_videos.py \
    --dataset_path /home/pawatchun/Desktop/projects/VideoQA/Qwen_playground/dataset/SQA/video \
    --start_from 100
```

### Skip SLAM (if already done)

```bash
python batch_process_videos.py \
    --dataset_path /home/pawatchun/Desktop/projects/VideoQA/Qwen_playground/dataset/SQA/video \
    --skip_slam
```

### Custom Output Directory

```bash
python batch_process_videos.py \
    --dataset_path /home/pawatchun/Desktop/projects/VideoQA/Qwen_playground/dataset/SQA/video \
    --output_base /path/to/custom/output
```

### Full Example with All Options

```bash
python batch_process_videos.py \
    --dataset_path /home/pawatchun/Desktop/projects/VideoQA/Qwen_playground/dataset/SQA/video \
    --output_base /path/to/output \
    --config configs/default.yaml \
    --yolo_model_size m \
    --conf_threshold 0.25 \
    --distance_threshold 1.0 \
    --filter_json /path/to/questions.json \
    --max_videos 10 \
    --skip_slam
```

## Output Structure

For each video, the script creates:

```
output_base/
  scene0000_00/                    # Video name (without extension)
    slam_results/
      depths.npy                   # Depth maps
      images.npy                   # RGB images
      trajectory.npy               # Camera poses
      scales.npy                   # Scale factors
      intrinsics.npy               # Camera intrinsics
      confs.npz                    # Confidence masks
      objects_yolo_world/
        object_map.npz             # Full object data
        virtual_object_list.txt    # Human-readable object list ⭐
        virtual_object_list.json    # Structured JSON data
        virtual_object_statistics.txt    # Statistics report
        virtual_object_statistics.json   # Statistics in JSON
```

### Key Output Files

- **`virtual_object_list.txt`**: Main output file with object list
  - Format: `{id}. {class} {material} {color} {size} location (x, y, z)`
  - Example: `1. remote metallic gray small location (1.16, 0.37, 1.96)`

- **`virtual_object_list.json`**: Structured data for programmatic access
  - Contains all object attributes, locations, confidence scores

- **`virtual_object_statistics.txt`**: Summary statistics
  - Object counts by class, material, color, size
  - Spatial distribution statistics

- **`processing_summary.txt`**: Batch processing summary
  - Total videos processed
  - Success/failure counts
  - Processing time
  - List of all results

## Processing Steps

For each video, the script runs 3 sequential steps:

### Step 1: SLAM (ViSTA-SLAM)
- Runs `run_video_simple.py`
- Creates 3D point cloud, camera trajectory, depth maps
- Time: ~2-5 minutes per video (depends on video length)
- Output: `slam_results/` folder with SLAM data

### Step 2: Object Mapping (YOLO-World)
- Runs `map_objects_to_slam_yolo_world.py`
- Detects objects in each frame
- Extracts attributes: color, size, material
- Maps objects to 3D point cloud
- Time: ~1-2 minutes per video
- Output: `object_map.npz`

### Step 3: Virtual Map Creation
- Runs `create_virtual_object_map.py`
- Groups nearby objects by class and attributes
- Generates representative object locations
- Creates statistics reports
- Time: ~10-30 seconds per video
- Output: `virtual_object_list.txt`, `.json`, and statistics files

## Processing Time Estimates

| Step | Time per Video | Notes |
|------|---------------|-------|
| SLAM | 2-5 minutes | Depends on video length |
| Object Mapping | 1-2 minutes | Depends on YOLO model size |
| Virtual Map | 10-30 seconds | Fast |
| **Total** | **3-8 minutes** | Per video |

### Batch Processing Estimates

- **10 videos**: ~30-80 minutes
- **100 videos**: ~5-13 hours
- **500 videos**: ~25-65 hours (can run overnight)
- **1000 videos**: ~50-130 hours (~2-5 days)

## Video File Matching (with --filter_json)

When using `--filter_json`, the script matches videos to scene IDs:

- **Exact match**: `scene0050_00.mp4` matches `scene0050_00` ✅
- **Prefix match**: `scene0050_00_extra.mp4` matches `scene0050_00` ✅
- **No match**: `scene0050_01.mp4` does NOT match `scene0050_00` ❌

The JSON file should have a structure like:
```json
{
  "questions": [
    {
      "scene_id": "scene0050_00",
      "question": "...",
      ...
    },
    ...
  ]
}
```

## Tips & Best Practices

### 1. Test First
Always test with a small subset before processing all videos:
```bash
--max_videos 5
```

### 2. Monitor Progress
Check `processing_summary.txt` regularly:
```bash
tail -f output_base/processing_summary.txt
```

### 3. Resume Processing
If interrupted, resume from last processed video:
```bash
--start_from 100  # Adjust number based on progress
```

### 4. Skip Completed Steps
If SLAM is already done, skip it:
```bash
--skip_slam
```

### 5. Filter by Scene IDs
For large datasets, filter to only relevant videos:
```bash
--filter_json /path/to/questions.json
```

### 6. Adjust YOLO Model
- Use `n` (nano) for faster processing
- Use `x` (extra large) for better accuracy
- Default `m` (medium) is a good balance

## Troubleshooting

### Out of Memory

**Symptoms**: Process crashes or system becomes unresponsive

**Solutions**:
- Use smaller YOLO model: `--yolo_model_size n`
- Process fewer videos at once: `--max_videos 10`
- Close other applications
- Use CPU instead of GPU (if GPU memory is issue)

### Timeout Errors

**Symptoms**: "timed out" messages in output

**Solutions**:
- Videos are processed sequentially (one at a time)
- Each step has timeout protection (SLAM: 1 hour, Object Mapping: 30 min)
- Failed videos are logged in summary
- Re-run with `--start_from N` to skip completed videos

### No Videos Found

**Symptoms**: "No video files found" message

**Solutions**:
- Check `--dataset_path` is correct
- Verify video files exist in the folder
- Check video file extensions (supports: .mp4, .avi, .mov, .mkv, .webm, .flv)
- If using `--filter_json`, check scene IDs match video filenames

### SLAM Fails

**Symptoms**: "SLAM failed" messages

**Solutions**:
- Check video file is valid (not corrupted)
- Verify SLAM config file exists and is valid
- Check video format is supported
- Try processing video individually to debug

### Object Mapping Fails

**Symptoms**: "Object mapping failed" messages

**Solutions**:
- Check CUDA/GPU is available (if using GPU)
- Verify YOLO model can be loaded
- Check disk space (object maps can be large)
- Try smaller YOLO model: `--yolo_model_size n`

### Filter JSON Not Working

**Symptoms**: All videos processed despite `--filter_json`

**Solutions**:
- Verify JSON file path is correct
- Check JSON structure has `questions` array with `scene_id` fields
- Verify video filenames match scene IDs
- Check console output for "Found X unique scene IDs" message

## Monitoring Progress

### Real-time Monitoring

The script prints progress for each video:
```
================================================================================
Processing: /path/to/video.mp4
Output: /path/to/output/video_name
================================================================================

[Step 1/3] Running SLAM...
[Step 2/3] Mapping objects with YOLO-World...
[Step 3/3] Creating virtual object map...

✓ Success! Object map saved to: ...
```

### Summary Report

After completion, check `processing_summary.txt`:
```
Batch Processing Summary
================================================================================

Dataset: /path/to/videos
Output: /path/to/output
Total videos: 100
Successful: 95
Failed: 5
Total time: 450.5 minutes

Results:
--------------------------------------------------------------------------------
SUCCESS: scene0000_00.mp4
  -> /path/to/output/scene0000_00/slam_results/objects_yolo_world/virtual_object_list.txt
...
```

## Advanced Usage

### Processing Specific Subset

Combine filtering options:
```bash
python batch_process_videos.py \
    --dataset_path /path/to/videos \
    --filter_json /path/to/questions.json \
    --start_from 50 \
    --max_videos 20
```

This processes videos 51-70 from the filtered list.

### Custom Configuration

Use custom SLAM config:
```bash
python batch_process_videos.py \
    --dataset_path /path/to/videos \
    --config configs/custom_config.yaml
```

## Dependencies

The script requires:
- ViSTA-SLAM (`run_video_simple.py`)
- YOLO-World object mapping (`map_objects_to_slam_yolo_world.py`)
- Virtual map creation (`create_virtual_object_map.py`)
- Python 3.7+
- All dependencies from `requirements.txt`

## Notes

- Videos are processed **sequentially** (one at a time)
- Each step checks if output already exists and skips if found
- Failed videos don't stop the batch process
- All errors are logged in the summary file
- Processing is resumable using `--start_from`

## Support

For issues or questions:
1. Check `processing_summary.txt` for error details
2. Review console output for specific error messages
3. Test with `--max_videos 1` to isolate issues
4. Verify all dependencies are installed correctly
