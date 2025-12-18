"""
Object Mapper: Integrates YOLO segmentation with SLAM to create 3D object maps.
Maps 2D object detections to 3D world coordinates using depth information.
"""

import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import os

try:
    from .yolo_segmentation import YOLOSegmentation, create_yolo_segmentation
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: YOLO segmentation not available")

from .utils.slam_utils import compute_local_pointclouds


@dataclass
class Object3D:
    """Represents a 3D object in the map."""
    class_id: int
    class_name: str
    confidence: float
    center_3d: np.ndarray  # [x, y, z] in world coordinates
    bbox_2d: np.ndarray  # [x1, y1, x2, y2] in image coordinates
    mask_2d: np.ndarray  # Boolean mask (H, W)
    points_3d: np.ndarray  # (N, 3) 3D points belonging to this object
    frame_idx: int  # Frame index where object was detected
    view_name: str  # Name of the view/frame


class ObjectMapper:
    """
    Maps 2D object detections to 3D world coordinates using SLAM depth information.
    """
    
    def __init__(self, 
                 yolo_model_name: str = "yolov8m-seg",
                 device: str = "cuda",
                 min_depth: float = 0.1,
                 max_depth: float = 100.0,
                 min_points_per_object: int = 10,
                 conf_threshold: float = 0.25):
        """
        Initialize Object Mapper.
        
        Args:
            yolo_model_name: YOLO model name (e.g., "yolov8m-seg")
            device: Device to run inference on
            min_depth: Minimum valid depth (meters)
            max_depth: Maximum valid depth (meters)
            min_points_per_object: Minimum number of 3D points required for an object
            conf_threshold: YOLO confidence threshold
        """
        if not YOLO_AVAILABLE:
            raise ImportError("YOLO segmentation is required. Please install ultralytics.")
        
        self.yolo = create_yolo_segmentation(
            model_name=yolo_model_name,
            device=device,
            conf_threshold=conf_threshold
        )
        self.device = device
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.min_points_per_object = min_points_per_object
        
        # Storage for objects
        self.objects_3d: List[Object3D] = []
        self.objects_by_frame: Dict[int, List[Object3D]] = {}
    
    def process_frame(self,
                     image: np.ndarray,
                     depth: np.ndarray,
                     pose: np.ndarray,
                     intrinsics: np.ndarray,
                     frame_idx: int,
                     view_name: str = None,
                     scale: float = 1.0) -> List[Object3D]:
        """
        Process a single frame: run YOLO segmentation and map objects to 3D.
        
        Args:
            image: Input image (H, W, 3) RGB uint8
            depth: Depth map (H, W) in meters (will be scaled by scale)
            pose: Camera pose (4, 4) transformation matrix (world to camera)
            intrinsics: Camera intrinsics (3, 3)
            frame_idx: Frame index
            view_name: Name of the view/frame
            scale: Scale factor for depth (from SLAM)
        
        Returns:
            List of Object3D objects detected in this frame
        """
        # Run YOLO segmentation
        seg_result = self.yolo.segment_image(image)
        
        if seg_result['masks'] is None or len(seg_result['masks']) == 0:
            return []
        
        # Scale depth
        scaled_depth = depth * scale
        
        # Convert to torch tensors and ensure they're on the same device
        depth_t = torch.from_numpy(scaled_depth).float().to(self.device)
        intrinsics_t = torch.from_numpy(intrinsics).float().to(self.device)
        if intrinsics_t.ndim == 2:
            intrinsics_t = intrinsics_t.unsqueeze(0)
        pose_t = torch.from_numpy(pose).float()
        
        # Compute local point cloud
        depth_t = depth_t.unsqueeze(0)  # Add batch dimension
        local_points = compute_local_pointclouds(depth_t, intrinsics_t)
        local_points = local_points[0].cpu().numpy()  # Remove batch dimension and move to CPU
        
        # Transform to world coordinates
        # pose is world-to-camera, so we need camera-to-world (inverse)
        pose_inv = np.linalg.inv(pose)
        R = pose_inv[:3, :3]
        t = pose_inv[:3, 3]
        
        # Transform points: world = R @ local + t
        H, W, _ = local_points.shape
        points_flat = local_points.reshape(-1, 3)
        world_points_flat = (R @ points_flat.T).T + t
        world_points = world_points_flat.reshape(H, W, 3)
        
        # Process each detected object
        objects_in_frame = []
        masks = seg_result['masks']
        boxes = seg_result['boxes']
        scores = seg_result['scores']
        class_ids = seg_result['class_ids']
        class_names = seg_result['class_names']
        
        for i in range(len(masks)):
            mask = masks[i]
            bbox = boxes[i] if boxes is not None else None
            score = scores[i]
            class_id = class_ids[i]
            class_name = class_names[i] if class_names else f"class_{class_id}"
            
            # Get 3D points for this object mask
            object_points_3d = world_points[mask]
            
            # Filter by depth
            depths = np.linalg.norm(object_points_3d - t, axis=1)
            valid_mask = (depths >= self.min_depth) & (depths <= self.max_depth)
            object_points_3d = object_points_3d[valid_mask]
            
            # Check minimum points requirement
            if len(object_points_3d) < self.min_points_per_object:
                continue
            
            # Compute object center (median for robustness)
            center_3d = np.median(object_points_3d, axis=0)
            
            # Create Object3D
            obj_3d = Object3D(
                class_id=int(class_id),
                class_name=class_name,
                confidence=float(score),
                center_3d=center_3d,
                bbox_2d=bbox if bbox is not None else np.array([0, 0, 0, 0]),
                mask_2d=mask,
                points_3d=object_points_3d,
                frame_idx=frame_idx,
                view_name=view_name or f"frame_{frame_idx}"
            )
            
            objects_in_frame.append(obj_3d)
        
        # Store objects
        self.objects_3d.extend(objects_in_frame)
        self.objects_by_frame[frame_idx] = objects_in_frame
        
        return objects_in_frame
    
    def get_all_objects(self) -> List[Object3D]:
        """Get all detected objects."""
        return self.objects_3d
    
    def get_objects_by_class(self, class_name: str) -> List[Object3D]:
        """Get all objects of a specific class."""
        return [obj for obj in self.objects_3d if obj.class_name == class_name]
    
    def get_objects_by_frame(self, frame_idx: int) -> List[Object3D]:
        """Get all objects detected in a specific frame."""
        return self.objects_by_frame.get(frame_idx, [])
    
    def save_objects(self, output_path: str):
        """
        Save object map to file.
        
        Args:
            output_path: Path to save the object map (npz format)
        """
        if len(self.objects_3d) == 0:
            print("Warning: No objects to save")
            return
        
        # Prepare data for saving
        class_ids = np.array([obj.class_id for obj in self.objects_3d])
        class_names = np.array([obj.class_name for obj in self.objects_3d], dtype=object)  # Use object dtype for strings
        confidences = np.array([obj.confidence for obj in self.objects_3d])
        centers_3d = np.array([obj.center_3d for obj in self.objects_3d])
        bboxes_2d = np.array([obj.bbox_2d for obj in self.objects_3d])
        frame_indices = np.array([obj.frame_idx for obj in self.objects_3d])
        view_names = np.array([obj.view_name for obj in self.objects_3d], dtype=object)  # Use object dtype for strings
        
        # Save points for each object (variable length, so save as object array)
        points_3d_list = np.array([obj.points_3d for obj in self.objects_3d], dtype=object)
        
        np.savez(
            output_path,
            class_ids=class_ids,
            class_names=class_names,
            confidences=confidences,
            centers_3d=centers_3d,
            bboxes_2d=bboxes_2d,
            frame_indices=frame_indices,
            view_names=view_names,
            points_3d_list=points_3d_list,
            num_objects=len(self.objects_3d),
            allow_pickle=True  # Required for object arrays
        )
        
        print(f"Saved {len(self.objects_3d)} objects to {output_path}")
    
    def load_objects(self, input_path: str):
        """
        Load object map from file.
        
        Args:
            input_path: Path to load the object map from
        """
        data = np.load(input_path, allow_pickle=True)
        
        class_ids = data['class_ids']
        class_names = data['class_names']
        confidences = data['confidences']
        centers_3d = data['centers_3d']
        bboxes_2d = data['bboxes_2d']
        frame_indices = data['frame_indices']
        view_names = data['view_names']
        points_3d_list = data['points_3d_list']
        
        self.objects_3d = []
        self.objects_by_frame = {}
        
        for i in range(len(class_ids)):
            obj = Object3D(
                class_id=int(class_ids[i]),
                class_name=str(class_names[i]),
                confidence=float(confidences[i]),
                center_3d=centers_3d[i],
                bbox_2d=bboxes_2d[i],
                mask_2d=None,  # Not saved (too large)
                points_3d=points_3d_list[i],
                frame_idx=int(frame_indices[i]),
                view_name=str(view_names[i])
            )
            self.objects_3d.append(obj)
            
            frame_idx = int(frame_indices[i])
            if frame_idx not in self.objects_by_frame:
                self.objects_by_frame[frame_idx] = []
            self.objects_by_frame[frame_idx].append(obj)
        
        print(f"Loaded {len(self.objects_3d)} objects from {input_path}")
    
    def get_statistics(self) -> Dict:
        """Get statistics about detected objects."""
        if len(self.objects_3d) == 0:
            return {"total_objects": 0}
        
        class_counts = {}
        for obj in self.objects_3d:
            class_counts[obj.class_name] = class_counts.get(obj.class_name, 0) + 1
        
        return {
            "total_objects": len(self.objects_3d),
            "unique_frames": len(self.objects_by_frame),
            "class_counts": class_counts,
            "avg_confidence": np.mean([obj.confidence for obj in self.objects_3d])
        }

