"""
YOLO Segmentation module for object segmentation in SLAM.
Uses Ultralytics YOLOv8-seg for instance segmentation.
"""

import torch
import numpy as np
import cv2
from typing import List, Tuple, Optional, Dict
import os

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: Ultralytics YOLO not installed. Please install it: pip install ultralytics")


class YOLOSegmentation:
    """
    YOLO segmentation wrapper for object segmentation in SLAM pipeline.
    """
    
    def __init__(self, 
                 model_path: str = "yolov8n-seg.pt",
                 device: str = "cuda",
                 conf_threshold: float = 0.25,
                 iou_threshold: float = 0.45):
        """
        Initialize YOLO segmentation model.
        
        Args:
            model_path: Path to YOLO model file (e.g., "yolov8n-seg.pt") or model name
            device: Device to run inference on ("cuda" or "cpu")
            conf_threshold: Confidence threshold for detections (0.0-1.0)
            iou_threshold: IoU threshold for NMS (0.0-1.0)
        """
        if not YOLO_AVAILABLE:
            raise ImportError("Ultralytics YOLO is not installed. Please install it: pip install ultralytics")
        
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Load YOLO model
        print(f"Loading YOLO model from {model_path}...")
        try:
            self.model = YOLO(model_path)
            # Move model to device
            if self.device != "cpu":
                self.model.to(self.device)
            print(f"YOLO model loaded on {self.device}")
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model: {e}")
    
    def segment_image(self, 
                     image: np.ndarray,
                     classes: Optional[List[int]] = None,
                     max_detections: int = 300) -> Dict:
        """
        Segment objects in a single image.
        
        Args:
            image: Input image as numpy array (H, W, 3) in RGB or BGR format, uint8
            classes: List of class IDs to detect (None for all classes)
            max_detections: Maximum number of detections to return
        
        Returns:
            Dictionary containing:
                - 'masks': List of segmentation masks (bool arrays) or numpy array (N, H, W)
                - 'boxes': Bounding boxes [[x1, y1, x2, y2], ...]
                - 'scores': Confidence scores for each detection
                - 'class_ids': Class IDs for each detection
                - 'class_names': Class names for each detection
        """
        # YOLO expects BGR format
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Assume RGB, convert to BGR
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image
        
        # Run inference
        results = self.model.predict(
            image_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=classes,
            max_det=max_detections,
            verbose=False
        )
        
        # Extract results from first result (single image)
        result = results[0]
        
        # Get masks, boxes, scores, class IDs
        masks = None
        if result.masks is not None:
            # Convert masks to numpy array (N, H, W) boolean
            masks = result.masks.data.cpu().numpy().astype(bool)
            # Resize masks to original image size if needed
            if masks.shape[1:] != image_bgr.shape[:2]:
                masks_resized = []
                for mask in masks:
                    mask_resized = cv2.resize(mask.astype(np.uint8), 
                                            (image_bgr.shape[1], image_bgr.shape[0]),
                                            interpolation=cv2.INTER_NEAREST).astype(bool)
                    masks_resized.append(mask_resized)
                masks = np.array(masks_resized)
        
        boxes = None
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()  # (N, 4) format: [x1, y1, x2, y2]
            scores = result.boxes.conf.cpu().numpy()  # (N,)
            class_ids = result.boxes.cls.cpu().numpy().astype(int)  # (N,)
            class_names = [result.names[cls_id] for cls_id in class_ids]
        else:
            scores = np.array([])
            class_ids = np.array([])
            class_names = []
        
        return {
            'masks': masks,
            'boxes': boxes,
            'scores': scores,
            'class_ids': class_ids,
            'class_names': class_names
        }
    
    def segment_video_frame(self,
                           frame: np.ndarray,
                           frame_idx: int = 0,
                           classes: Optional[List[int]] = None,
                           max_detections: int = 300) -> Dict:
        """
        Segment objects in a video frame.
        
        Args:
            frame: Input frame as numpy array (H, W, 3) in RGB or BGR format, uint8
            frame_idx: Frame index (for compatibility, not used by YOLO)
            classes: List of class IDs to detect (None for all classes)
            max_detections: Maximum number of detections to return
        
        Returns:
            Dictionary containing masks, boxes, scores, class_ids, class_names
        """
        return self.segment_image(frame, classes=classes, max_detections=max_detections)
    
    def get_all_segments(self, image: np.ndarray, classes: Optional[List[int]] = None) -> Dict:
        """
        Get all segments in an image.
        
        Args:
            image: Input image (H, W, 3) RGB or BGR uint8
            classes: List of class IDs to detect (None for all classes)
        
        Returns:
            Dictionary with all detected segments
        """
        return self.segment_image(image, classes=classes)
    
    def visualize_masks(self, 
                       image: np.ndarray,
                       masks: Optional[np.ndarray] = None,
                       boxes: Optional[np.ndarray] = None,
                       scores: Optional[np.ndarray] = None,
                       class_names: Optional[List[str]] = None,
                       alpha: float = 0.5) -> np.ndarray:
        """
        Visualize segmentation masks on image.
        
        Args:
            image: Original image (H, W, 3) RGB or BGR uint8
            masks: Boolean mask array (N, H, W) or (H, W) or None
            boxes: Bounding boxes (N, 4) format [x1, y1, x2, y2] or None
            scores: Confidence scores (N,) or None
            class_names: Class names list (N,) or None
            alpha: Transparency of mask overlay
        
        Returns:
            Image with masks overlaid (RGB format)
        """
        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Check if BGR (common OpenCV format)
            vis_image = image.copy()
            # Assume it's already in the correct format
        else:
            vis_image = image.copy()
        
        # If masks is None, return original image
        if masks is None:
            return vis_image
        
        # Handle single mask
        if masks.ndim == 2:
            masks = masks[None, ...]
        
        # Generate random colors for each mask
        num_masks = len(masks)
        colors = np.random.randint(0, 255, size=(num_masks, 3), dtype=np.uint8)
        
        # Draw masks
        for i, mask in enumerate(masks):
            color = colors[i].tolist()
            mask_image = np.zeros_like(vis_image)
            mask_image[mask] = color
            vis_image = cv2.addWeighted(vis_image, 1 - alpha, mask_image, alpha, 0)
        
        # Draw bounding boxes and labels if provided
        if boxes is not None:
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.astype(int)
                color = colors[i].tolist()
                # Draw box
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                if class_names is not None and i < len(class_names):
                    label = class_names[i]
                    if scores is not None and i < len(scores):
                        label += f" {scores[i]:.2f}"
                    
                    # Get text size
                    (text_width, text_height), baseline = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                    )
                    
                    # Draw text background
                    cv2.rectangle(vis_image, 
                                (x1, y1 - text_height - baseline - 5),
                                (x1 + text_width, y1),
                                color, -1)
                    
                    # Draw text
                    cv2.putText(vis_image, label,
                              (x1, y1 - baseline - 2),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                              (255, 255, 255), 1)
        
        return vis_image
    
    def get_class_names(self) -> Dict[int, str]:
        """
        Get mapping of class IDs to class names.
        
        Returns:
            Dictionary mapping class_id -> class_name
        """
        return self.model.names


def create_yolo_segmentation(model_name: str = "yolov8m-seg",
                             device: str = "cuda",
                             conf_threshold: float = 0.25,
                             iou_threshold: float = 0.45) -> YOLOSegmentation:
    """
    Convenience function to create YOLO segmentation with default model.
    
    Args:
        model_name: Model name or path to custom model. Available models:
                   - yolov8n-seg: Nano (fastest, least accurate, ~6MB)
                   - yolov8s-seg: Small (fast, moderate accuracy, ~22MB)
                   - yolov8m-seg: Medium (balanced, good accuracy, ~52MB) [DEFAULT]
                   - yolov8l-seg: Large (slower, high accuracy, ~88MB)
                   - yolov8x-seg: Extra Large (slowest, highest accuracy, ~136MB)
                   - yolov11n-seg, yolov11s-seg, yolov11m-seg, yolov11l-seg, yolov11x-seg (newer, better accuracy)
        device: Device to use
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold
    
    Returns:
        YOLOSegmentation instance
    """
    # Add .pt extension if not present
    if not model_name.endswith('.pt'):
        model_name = f"{model_name}.pt"
    
    return YOLOSegmentation(
        model_path=model_name,
        device=device,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold
    )

