"""
YOLO-World Segmentation with enhanced attribute extraction.
YOLO-World combines YOLO detection with CLIP for open-vocabulary understanding.
Better than YOLO+CLIP for attribute extraction.
"""

import torch
import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple
import os

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

try:
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False


class YOLOWorldSegmentation:
    """
    YOLO-World segmentation with enhanced attribute extraction.
    Uses YOLO-World for better open-vocabulary understanding.
    """
    
    def __init__(self,
                 model_size: str = "m",  # n, s, m, l, x
                 device: str = "cuda",
                 conf_threshold: float = 0.25):
        """
        Initialize YOLO-World segmentation model.
        
        Args:
            model_size: Model size - 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
            device: Device to run inference on
            conf_threshold: Confidence threshold
        """
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.conf_threshold = conf_threshold
        
        if not YOLO_AVAILABLE:
            raise ImportError("Ultralytics YOLO is required. Install: pip install ultralytics")
        
        # YOLO-World model name
        model_name = f"yolo11{model_size}-world-seg.pt"
        print(f"Loading YOLO-World model: {model_name}...")
        
        try:
            self.model = YOLO(model_name)
            if self.device != "cpu":
                self.model.to(self.device)
        except Exception as e:
            print(f"Warning: YOLO-World model not available, falling back to YOLOv8: {e}")
            # Fallback to regular YOLO
            model_name = f"yolov8{model_size}-seg.pt"
            self.model = YOLO(model_name)
            if self.device != "cpu":
                self.model.to(self.device)
            self.is_world = False
        else:
            self.is_world = True
        
        # Initialize CLIP for attribute extraction (if YOLO-World doesn't have it built-in)
        if CLIP_AVAILABLE:
            print("Loading CLIP for attribute extraction...")
            try:
                self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
                self.clip_model.eval()
                self.use_clip = True
            except Exception as e:
                print(f"Warning: CLIP not available: {e}")
                self.use_clip = False
        else:
            self.use_clip = False
        
        # Attribute vocabularies
        self.colors = [
            "black", "white", "red", "blue", "green", "yellow", "orange", 
            "purple", "pink", "brown", "gray", "grey", "beige", "tan",
            "silver", "gold", "bronze", "wooden", "transparent", "clear"
        ]
        
        self.sizes = [
            "tiny", "small", "medium", "large", "huge", "enormous",
            "big", "little", "mini", "giant", "massive"
        ]
        
        self.materials = [
            "wood", "wooden", "metal", "metallic", "plastic", "glass",
            "fabric", "cloth", "leather", "ceramic", "stone", "concrete",
            "paper", "cardboard", "foam", "rubber", "synthetic"
        ]
        
        print("✓ Model loaded successfully")
        if self.is_world:
            print("  Using YOLO-World (open-vocabulary detection enabled)")
        else:
            print("  Using YOLOv8 (standard detection)")
    
    def set_classes(self, classes: List[str]):
        """
        Set custom classes for YOLO-World (open-vocabulary).
        Only works with YOLO-World models.
        
        Args:
            classes: List of class names to detect (e.g., ["black table", "large chair"])
        """
        if self.is_world:
            self.model.set_classes(classes)
            print(f"Set custom classes: {classes}")
        else:
            print("Warning: set_classes only works with YOLO-World models")
    
    def extract_attributes_clip(self, image: np.ndarray, mask: np.ndarray) -> Dict:
        """Extract attributes using CLIP (fallback method)."""
        if not self.use_clip:
            return self._empty_attributes()
        
        try:
            # Extract object region
            coords = np.column_stack(np.where(mask))
            if len(coords) == 0:
                return self._empty_attributes()
            
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            
            padding = 10
            y_min = max(0, y_min - padding)
            x_min = max(0, x_min - padding)
            y_max = min(image.shape[0], y_max + padding)
            x_max = min(image.shape[1], x_max + padding)
            
            cropped = image[y_min:y_max, x_min:x_max]
            cropped_mask = mask[y_min:y_max, x_min:x_max]
            masked_crop = cropped.copy()
            masked_crop[~cropped_mask] = 0
            
            masked_crop_resized = cv2.resize(masked_crop, (224, 224))
            
            from PIL import Image
            pil_image = Image.fromarray(masked_crop_resized)
            image_tensor = self.clip_preprocess(pil_image).unsqueeze(0).to(self.device)
            
            attributes = {}
            
            # Color
            color_texts = [f"a {c} object" for c in self.colors]
            color_scores = self._score_texts_clip(image_tensor, color_texts)
            color_idx = color_scores.argmax()
            attributes['color'] = self.colors[color_idx]
            attributes['color_scores'] = {c: float(s) for c, s in zip(self.colors, color_scores)}
            
            # Size
            bbox_area = (x_max - x_min) * (y_max - y_min)
            image_area = image.shape[0] * image.shape[1]
            relative_size = bbox_area / image_area
            
            size_mapping = {
                "tiny": (0, 0.01), "small": (0.01, 0.05), "medium": (0.05, 0.15),
                "large": (0.15, 0.35), "huge": (0.35, 0.6), "enormous": (0.6, 1.0)
            }
            
            detected_size = "medium"
            for size, (min_val, max_val) in size_mapping.items():
                if min_val <= relative_size < max_val:
                    detected_size = size
                    break
            
            attributes['size'] = detected_size
            attributes['relative_size'] = float(relative_size)
            
            # Material
            material_texts = [f"a {m} object" for m in self.materials]
            material_scores = self._score_texts_clip(image_tensor, material_texts)
            material_idx = material_scores.argmax()
            attributes['material'] = self.materials[material_idx]
            attributes['material_scores'] = {m: float(s) for m, s in zip(self.materials, material_scores)}
            
            return attributes
        except Exception as e:
            return self._empty_attributes()
    
    def _score_texts_clip(self, image_tensor: torch.Tensor, texts: List[str]) -> torch.Tensor:
        """Score image against text descriptions using CLIP."""
        with torch.no_grad():
            text_tokens = clip.tokenize(texts).to(self.device)
            image_features = self.clip_model.encode_image(image_tensor)
            text_features = self.clip_model.encode_text(text_tokens)
            
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            return similarity.squeeze(0)
    
    def _empty_attributes(self) -> Dict:
        """Return empty attributes dict."""
        return {
            'color': 'unknown',
            'size': 'unknown',
            'material': 'unknown',
            'color_scores': {},
            'size_scores': {},
            'material_scores': {},
            'relative_size': 0.0
        }
    
    def segment_with_attributes(self,
                                image: np.ndarray,
                                extract_attributes: bool = True,
                                custom_classes: Optional[List[str]] = None) -> List[Dict]:
        """
        Segment objects and extract attributes.
        
        Args:
            image: Input image (H, W, 3) RGB or BGR
            extract_attributes: Whether to extract attributes
            custom_classes: Custom classes for YOLO-World (e.g., ["black table", "large chair"])
        
        Returns:
            List of object dictionaries with attributes
        """
        # Set custom classes if provided (YOLO-World only)
        if custom_classes and self.is_world:
            self.set_classes(custom_classes)
        
        # Convert to BGR if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.dtype == np.uint8 else image
        else:
            image_bgr = image
        
        # Run YOLO-World/YOLO segmentation
        results = self.model.predict(
            image_bgr,
            conf=self.conf_threshold,
            verbose=False
        )
        
        result = results[0]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        objects = []
        
        if result.masks is None:
            return objects
        
        masks = result.masks.data.cpu().numpy() if hasattr(result.masks, 'data') else result.masks
        boxes = result.boxes.xyxy.cpu().numpy() if hasattr(result.boxes, 'xyxy') else result.boxes.xyxy
        scores = result.boxes.conf.cpu().numpy() if hasattr(result.boxes, 'conf') else result.boxes.conf
        class_ids = result.boxes.cls.cpu().numpy().astype(int) if hasattr(result.boxes, 'cls') else result.boxes.cls
        
        class_names = result.names if hasattr(result, 'names') else {}
        
        # Resize masks to image size if needed
        if masks.shape[1:] != image_rgb.shape[:2]:
            masks_resized = []
            for mask in masks:
                mask_resized = cv2.resize(mask.astype(np.uint8),
                                         (image_rgb.shape[1], image_rgb.shape[0]),
                                         interpolation=cv2.INTER_NEAREST).astype(bool)
                masks_resized.append(mask_resized)
            masks = np.array(masks_resized)
        
        for i in range(len(masks)):
            mask = masks[i].astype(bool)
            bbox = boxes[i].astype(int)
            score = float(scores[i])
            class_id = int(class_ids[i])
            class_name = class_names.get(class_id, f"class_{class_id}")
            
            # Extract attributes
            if extract_attributes:
                if self.is_world and hasattr(self.model, 'extract_attributes'):
                    # YOLO-World might have built-in attribute extraction
                    attributes = self.extract_attributes_clip(image_rgb, mask)
                else:
                    attributes = self.extract_attributes_clip(image_rgb, mask)
            else:
                attributes = self._empty_attributes()
            
            # Build description
            color = attributes.get('color', 'unknown')
            size = attributes.get('size', 'unknown')
            material = attributes.get('material', 'unknown')
            
            desc_parts = []
            if size != 'unknown':
                desc_parts.append(size.capitalize())
            if color != 'unknown':
                desc_parts.append(color)
            if material != 'unknown':
                desc_parts.append(material)
            desc_parts.append(class_name)
            
            description = ' '.join(desc_parts)
            
            objects.append({
                'mask': mask,
                'bbox': bbox.tolist(),
                'class_id': class_id,
                'class_name': class_name,
                'confidence': score,
                'attributes': attributes,
                'description': description
            })
        
        return objects
    
    def visualize(self, image: np.ndarray, objects: List[Dict], show_attributes: bool = True) -> np.ndarray:
        """Visualize segmented objects with attributes."""
        vis_image = image.copy()
        
        for obj in objects:
            mask = obj['mask']
            bbox = obj['bbox']
            description = obj.get('description', obj['class_name'])
            confidence = obj['confidence']
            
            color = np.random.randint(0, 255, 3).tolist()
            vis_image[mask] = vis_image[mask] * 0.6 + np.array(color) * 0.4
            
            x1, y1, x2, y2 = bbox
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            if show_attributes:
                text = f"{description} ({confidence:.2f})"
            else:
                text = f"{obj['class_name']} ({confidence:.2f})"
            
            (text_width, text_height), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(vis_image,
                         (x1, y1 - text_height - baseline - 5),
                         (x1 + text_width, y1),
                         color, -1)
            cv2.putText(vis_image, text, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return vis_image


def create_yolo_world_segmentation(model_size: str = "m",
                                   device: str = "cuda",
                                   conf_threshold: float = 0.25) -> YOLOWorldSegmentation:
    """Create YOLO-World segmentation instance."""
    return YOLOWorldSegmentation(
        model_size=model_size,
        device=device,
        conf_threshold=conf_threshold
    )

