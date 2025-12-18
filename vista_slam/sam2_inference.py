"""
SAM2 (Segment Anything Model 2) inference module for object segmentation in SLAM.
Based on: https://github.com/facebookresearch/sam2
"""

import torch
import numpy as np
import cv2
from typing import List, Tuple, Optional, Dict
import os

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.sam2_video_predictor import SAM2VideoPredictor
    SAM2_AVAILABLE = True
except ImportError:
    SAM2_AVAILABLE = False
    print("Warning: SAM2 not installed. Please install it from https://github.com/facebookresearch/sam2")


class SAM2Inference:
    """
    SAM2 inference wrapper for object segmentation in SLAM pipeline.
    """
    
    def __init__(self, 
                 config_file: str,
                 checkpoint_path: str,
                 device: str = "cuda",
                 model_type: str = "image"):  # "image" or "video"
        """
        Initialize SAM2 model.
        
        Args:
            config_file: Path to SAM2 config file (e.g., sam2/configs/sam2.1/sam2.1_hiera_t.yaml)
            checkpoint_path: Path to SAM2 checkpoint file
            device: Device to run inference on ("cuda" or "cpu")
            model_type: Type of model to use ("image" for single images, "video" for video sequences)
        """
        if not SAM2_AVAILABLE:
            raise ImportError("SAM2 is not installed. Please install it first.")
        
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.model_type = model_type
        self._temp_dir = None  # For temporary frame storage
        
        # For video predictor, use from_pretrained which is more reliable
        if model_type == "video":
            # Map checkpoint/model names to HuggingFace model IDs
            # Extract model name from checkpoint path or use a default mapping
            checkpoint_name = os.path.basename(checkpoint_path) if checkpoint_path else ""
            model_name_to_hf_id = {
                "sam2.1_hiera_tiny": "facebook/sam2-hiera-tiny",
                "sam2.1_hiera_small": "facebook/sam2-hiera-small", 
                "sam2.1_hiera_base_plus": "facebook/sam2-hiera-base-plus",
                "sam2.1_hiera_large": "facebook/sam2-hiera-large",
            }
            
            # Try to match checkpoint name to HF model ID
            hf_model_id = None
            for key, hf_id in model_name_to_hf_id.items():
                if key in checkpoint_name.lower() or key.replace("sam2.1_", "") in checkpoint_name.lower():
                    hf_model_id = hf_id
                    break
            
            if hf_model_id:
                try:
                    print(f"Loading SAM2 video model from HuggingFace: {hf_model_id}...")
                    self.predictor = SAM2VideoPredictor.from_pretrained(hf_model_id)
                    if self.device != "cpu":
                        self.predictor = self.predictor.to(self.device)
                    self.sam2_model = self.predictor  # For compatibility
                    print(f"SAM2 model loaded on {self.device}")
                    return
                except Exception as e:
                    print(f"Warning: Could not load from HuggingFace ({e}), falling back to local checkpoint...")
        
        # Fallback: build from local checkpoint (for image models or if HF fails)
        print(f"Loading SAM2 model from {checkpoint_path}...")
        self.sam2_model = build_sam2(config_file, checkpoint_path, device=self.device)
        
        # Initialize predictor based on model type
        if model_type == "image":
            self.predictor = SAM2ImagePredictor(self.sam2_model)
        else:
            # For video with local checkpoint, we need to properly construct the predictor
            # This is complex, so we'll use from_pretrained above when possible
            raise NotImplementedError(
                "Video predictor with local checkpoint requires complex initialization. "
                "Please use HuggingFace model IDs or ensure the model name matches a known HF model."
            )
        
        print(f"SAM2 model loaded on {self.device}")
    
    def segment_image(self, 
                     image: np.ndarray,
                     points: Optional[List[Tuple[int, int]]] = None,
                     point_labels: Optional[List[int]] = None,
                     boxes: Optional[List[List[float]]] = None,
                     multimask_output: bool = True) -> Dict:
        """
        Segment objects in a single image.
        
        Args:
            image: Input image as numpy array (H, W, 3) in RGB format, uint8
            points: List of (x, y) coordinates for point prompts
            point_labels: List of labels (1 for foreground, 0 for background) for each point
            boxes: List of bounding boxes [[x1, y1, x2, y2], ...]
            multimask_output: Whether to return multiple masks
        
        Returns:
            Dictionary containing:
                - 'masks': List of segmentation masks (bool arrays)
                - 'scores': Confidence scores for each mask
                - 'logits': Raw logits for each mask
        """
        if self.model_type != "image":
            raise ValueError("Use segment_video for video sequences")
        
        # Set image
        self.predictor.set_image(image)
        
        # Run prediction
        if points is not None and point_labels is not None:
            masks, scores, logits = self.predictor.predict(
                point_coords=np.array(points),
                point_labels=np.array(point_labels),
                multimask_output=multimask_output
            )
        elif boxes is not None:
            boxes_array = np.array(boxes)
            masks, scores, logits = self.predictor.predict(
                box=boxes_array,
                multimask_output=multimask_output
            )
        else:
            # Automatic segmentation - use grid of points
            h, w = image.shape[:2]
            points = [[w//2, h//2]]  # Center point
            point_labels = [1]  # Foreground
            masks, scores, logits = self.predictor.predict(
                point_coords=np.array(points),
                point_labels=np.array(point_labels),
                multimask_output=multimask_output
            )
        
        return {
            'masks': masks,
            'scores': scores,
            'logits': logits
        }
    
    def init_video(self, frames: List[np.ndarray] = None, video_path: str = None) -> object:
        """
        Initialize video state with frames for video predictor.
        
        Args:
            frames: List of video frames, each as numpy array (H, W, 3) in RGB format, uint8
            video_path: Path to video file (MP4) or folder of images (JPEG)
        
        Returns:
            Video state object for propagation
        """
        if self.model_type != "video":
            raise ValueError("Video predictor requires model_type='video'")
        
        # SAM2's init_state expects video_path (MP4) or image folder (JPEG)
        # If frames are provided, we need to save them temporarily
        if frames is not None and video_path is None:
            # Save frames temporarily as images
            import tempfile
            import os
            temp_dir = tempfile.mkdtemp(prefix="sam2_frames_")
            for i, frame in enumerate(frames):
                # Convert RGB to BGR for OpenCV
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(temp_dir, f"{i:06d}.jpg"), frame_bgr)
            video_path = temp_dir
            self._temp_dir = temp_dir  # Store for cleanup
        
        if video_path is None:
            raise ValueError("Either frames or video_path must be provided")
        
        # Initialize state with video path
        with torch.inference_mode():
            state = self.predictor.init_state(video_path=video_path)
        
        return state
    
    def add_video_prompt(self,
                        state: object,
                        frame_idx: int,
                        object_id: int,
                        points: Optional[List[Tuple[int, int]]] = None,
                        point_labels: Optional[List[int]] = None,
                        boxes: Optional[List[List[float]]] = None) -> Tuple[int, List[int], np.ndarray]:
        """
        Add prompt (points or boxes) to a video frame.
        
        Args:
            state: Video state from init_video()
            frame_idx: Frame index where prompt is added
            object_id: Object identifier
            points: List of (x, y) coordinates
            point_labels: List of labels (1=foreground, 0=background)
            boxes: List of bounding boxes [[x1, y1, x2, y2], ...]
        
        Returns:
            Tuple of (frame_idx, object_ids, masks)
        """
        if self.model_type != "video":
            raise ValueError("Use segment_image for single images")
        
        if points is not None and point_labels is not None:
            points_array = np.array(points, dtype=np.float32)
            labels_array = np.array(point_labels, dtype=np.int32)
            frame_idx, object_ids, masks = self.predictor.add_new_points_or_box(
                state, frame_idx, object_id, points_array, labels_array
            )
        elif boxes is not None:
            boxes_array = np.array(boxes, dtype=np.float32)
            frame_idx, object_ids, masks = self.predictor.add_new_points_or_box(
                state, frame_idx, object_id, boxes_array
            )
        else:
            raise ValueError("Either points or boxes must be provided")
        
        return frame_idx, object_ids, masks
    
    def propagate_video(self, state: object):
        """
        Propagate prompts through the entire video.
        
        Args:
            state: Video state from init_video()
        
        Yields:
            Tuple of (frame_idx, object_ids, masks) for each frame
        """
        if self.model_type != "video":
            raise ValueError("Use segment_image for single images")
        
        for frame_idx, object_ids, masks in self.predictor.propagate_in_video(state):
            yield frame_idx, object_ids, masks
    
    def segment_video_frame(self,
                           frame: np.ndarray,
                           frame_idx: int,
                           points: Optional[List[Tuple[int, int]]] = None,
                           point_labels: Optional[List[int]] = None,
                           boxes: Optional[List[List[float]]] = None) -> Dict:
        """
        Segment objects in a video frame (for video predictor).
        Note: This is a convenience method. For better video tracking, use init_video() and propagate_video().
        
        Args:
            frame: Input frame as numpy array (H, W, 3) in RGB format, uint8
            frame_idx: Frame index in the video sequence
            points: List of (x, y) coordinates for point prompts
            point_labels: List of labels (1 for foreground, 0 for background)
            boxes: List of bounding boxes [[x1, y1, x2, y2], ...]
        
        Returns:
            Dictionary containing masks, scores, and object IDs
        """
        if self.model_type != "video":
            raise ValueError("Use segment_image for single images")
        
        # Set frame
        self.predictor.set_image(frame, frame_idx)
        
        # Run prediction
        if points is not None and point_labels is not None:
            masks, scores, object_ids = self.predictor.predict(
                frame_idx=frame_idx,
                point_coords=np.array(points),
                point_labels=np.array(point_labels)
            )
        elif boxes is not None:
            boxes_array = np.array(boxes)
            masks, scores, object_ids = self.predictor.predict(
                frame_idx=frame_idx,
                box=boxes_array
            )
        else:
            # Automatic segmentation
            h, w = frame.shape[:2]
            points = [[w//2, h//2]]
            point_labels = [1]
            masks, scores, object_ids = self.predictor.predict(
                frame_idx=frame_idx,
                point_coords=np.array(points),
                point_labels=np.array(point_labels)
            )
        
        return {
            'masks': masks,
            'scores': scores,
            'object_ids': object_ids
        }
    
    def get_all_segments(self, image: np.ndarray, num_points: int = 9) -> Dict:
        """
        Get all segments in an image using a grid of points.
        
        Args:
            image: Input image (H, W, 3) RGB uint8
            num_points: Number of points in grid (e.g., 9 for 3x3 grid)
        
        Returns:
            Dictionary with all detected segments
        """
        h, w = image.shape[:2]
        
        # Create grid of points
        grid_size = int(np.sqrt(num_points))
        points = []
        for i in range(grid_size):
            for j in range(grid_size):
                x = int((j + 0.5) * w / grid_size)
                y = int((i + 0.5) * h / grid_size)
                points.append([x, y])
        
        point_labels = [1] * len(points)  # All foreground
        
        return self.segment_image(image, points=points, point_labels=point_labels, multimask_output=False)
    
    def visualize_masks(self, 
                       image: np.ndarray,
                       masks: np.ndarray,
                       alpha: float = 0.5) -> np.ndarray:
        """
        Visualize segmentation masks on image.
        
        Args:
            image: Original image (H, W, 3) RGB uint8
            masks: Boolean mask array (N, H, W) or (H, W)
            alpha: Transparency of mask overlay
        
        Returns:
            Image with masks overlaid
        """
        if masks.ndim == 2:
            masks = masks[None, ...]
        
        vis_image = image.copy()
        colors = np.random.randint(0, 255, size=(len(masks), 3), dtype=np.uint8)
        
        for i, mask in enumerate(masks):
            color = colors[i].tolist()
            mask_image = np.zeros_like(vis_image)
            mask_image[mask] = color
            vis_image = cv2.addWeighted(vis_image, 1 - alpha, mask_image, alpha, 0)
        
        return vis_image


def create_sam2_inference(config_file: str = None,
                         checkpoint_path: str = None,
                         model_name: str = "sam2.1_hiera_tiny",
                         device: str = "cuda",
                         model_type: str = "image") -> SAM2Inference:
    """
    Convenience function to create SAM2 inference with default paths.
    
    Args:
        config_file: Path to config file (if None, uses default)
        checkpoint_path: Path to checkpoint (if None, uses default)
        model_name: Model name (sam2.1_hiera_tiny, sam2.1_hiera_small, etc.)
        device: Device to use
        model_type: "image" or "video"
    
    Returns:
        SAM2Inference instance
    """
    # Default paths (user should download checkpoints)
    if config_file is None:
        # SAM2 uses Hydra for config management
        # The correct format is: "configs/sam2.1/sam2.1_hiera_t" (without .yaml extension)
        model_name_to_hydra_config = {
            "sam2.1_hiera_tiny": "configs/sam2.1/sam2.1_hiera_t",
            "sam2.1_hiera_small": "configs/sam2.1/sam2.1_hiera_s",
            "sam2.1_hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+",
            "sam2.1_hiera_large": "configs/sam2.1/sam2.1_hiera_l",
            "sam2_hiera_tiny": "configs/sam2/sam2_hiera_t",
            "sam2_hiera_small": "configs/sam2/sam2_hiera_s",
            "sam2_hiera_base_plus": "configs/sam2/sam2_hiera_b+",
            "sam2_hiera_large": "configs/sam2/sam2_hiera_l",
        }
        
        config_file = model_name_to_hydra_config.get(model_name)
        
        if config_file is None:
            raise FileNotFoundError(
                f"Unknown model name '{model_name}'. "
                f"Supported models: {list(model_name_to_hydra_config.keys())}. "
                f"Or specify config_file path directly (format: 'configs/sam2.1/sam2.1_hiera_t')."
            )
    
    if checkpoint_path is None:
        # User needs to download checkpoint
        checkpoint_urls = {
            "sam2.1_hiera_tiny": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
            "sam2.1_hiera_small": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
            "sam2.1_hiera_base_plus": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
            "sam2.1_hiera_large": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
        }
        
        checkpoint_name = f"{model_name}.pt"
        possible_paths = [
            f"pretrains/{checkpoint_name}",
            f"checkpoints/{checkpoint_name}",
            f"../sam2/checkpoints/{checkpoint_name}",
        ]
        
        checkpoint_path = None
        for path in possible_paths:
            if os.path.exists(path):
                checkpoint_path = path
                break
        
        if checkpoint_path is None:
            print(f"Checkpoint not found. Please download from: {checkpoint_urls.get(model_name, 'N/A')}")
            print(f"Expected path: pretrains/{checkpoint_name}")
            raise FileNotFoundError(f"Could not find SAM2 checkpoint. Please download it first.")
    
    return SAM2Inference(config_file, checkpoint_path, device=device, model_type=model_type)

