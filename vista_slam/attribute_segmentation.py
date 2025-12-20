"""
Attribute-based Segmentation using CLIP + YOLO/SAM.
Extracts object attributes (color, size, material, etc.) and segments objects.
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


class AttributeSegmentation:
    """
    Segments objects and extracts attributes (color, size, material, etc.) using CLIP + YOLO.
    """
    
    def __init__(self,
                 yolo_model: str = "yolov8m-seg",
                 clip_model: str = "ViT-B/32",
                 device: str = "cuda",
                 conf_threshold: float = 0.25):
        """
        Initialize Attribute Segmentation model.
        
        Args:
            yolo_model: YOLO model name (e.g., "yolov8m-seg")
            clip_model: CLIP model name (e.g., "ViT-B/32", "ViT-L/14")
            device: Device to run inference on
            conf_threshold: YOLO confidence threshold
        """
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.conf_threshold = conf_threshold
        
        # Initialize YOLO
        if not YOLO_AVAILABLE:
            raise ImportError("Ultralytics YOLO is required. Install: pip install ultralytics")
        
        print(f"Loading YOLO model: {yolo_model}...")
        self.yolo = YOLO(yolo_model)
        if self.device != "cpu":
            self.yolo.to(self.device)
        
        # Initialize CLIP
        if not CLIP_AVAILABLE:
            raise ImportError("CLIP is required. Install: pip install git+https://github.com/openai/CLIP.git")
        
        print(f"Loading CLIP model: {clip_model}...")
        self.clip_model, self.clip_preprocess = clip.load(clip_model, device=self.device)
        self.clip_model.eval()
        
        # Define attribute templates
        self.color_templates = [
            "a {color} object",
            "an object that is {color}",
            "something {color}",
        ]
        
        self.size_templates = [
            "a {size} object",
            "an object that is {size}",
            "something {size}",
        ]
        
        self.material_templates = [
            "a {material} object",
            "an object made of {material}",
            "something {material}",
        ]
        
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
        
        print("✓ Models loaded successfully")
    
    def extract_attributes(self, 
                          image: np.ndarray,
                          mask: np.ndarray,
                          class_name: str = None) -> Dict[str, any]:
        """
        Extract attributes (color, size, material) from an object region.
        
        Args:
            image: Full image (H, W, 3) RGB
            mask: Binary mask (H, W) for the object
            class_name: Optional class name for context
        
        Returns:
            Dictionary with attributes:
                - 'color': Detected color
                - 'size': Detected size
                - 'material': Detected material
                - 'color_scores': Confidence scores for colors
                - 'size_scores': Confidence scores for sizes
                - 'material_scores': Confidence scores for materials
        """
        # Extract object region
        masked_image = image.copy()
        masked_image[~mask] = 0  # Set background to black
        
        # Crop to bounding box for efficiency
        coords = np.column_stack(np.where(mask))
        if len(coords) == 0:
            return self._empty_attributes()
        
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        
        # Add padding
        padding = 10
        y_min = max(0, y_min - padding)
        x_min = max(0, x_min - padding)
        y_max = min(image.shape[0], y_max + padding)
        x_max = min(image.shape[1], x_max + padding)
        
        cropped = image[y_min:y_max, x_min:x_max]
        cropped_mask = mask[y_min:y_max, x_min:x_max]
        
        # Apply mask to cropped region
        masked_crop = cropped.copy()
        masked_crop[~cropped_mask] = 0
        
        # Resize for CLIP (224x224)
        masked_crop_resized = cv2.resize(masked_crop, (224, 224))
        
        # Convert to tensor and preprocess using CLIP's preprocessing
        from PIL import Image
        import torchvision.transforms as transforms
        
        # CLIP expects PIL Image
        pil_image = Image.fromarray(masked_crop_resized)
        image_tensor = self.clip_preprocess(pil_image).unsqueeze(0).to(self.device)
        
        # Extract attributes
        attributes = {}
        
        # Color
        color_texts = [t.format(color=c) for c in self.colors for t in self.color_templates[:1]]
        color_scores = self._score_texts(image_tensor, color_texts)
        color_idx = color_scores.argmax()
        attributes['color'] = self.colors[color_idx // len(self.color_templates[:1])]
        attributes['color_scores'] = {c: float(s) for c, s in zip(self.colors, 
            color_scores.view(-1, len(self.color_templates[:1])).mean(dim=1))}
        
        # Size (based on bounding box area)
        bbox_area = (x_max - x_min) * (y_max - y_min)
        image_area = image.shape[0] * image.shape[1]
        relative_size = bbox_area / image_area
        
        size_mapping = {
            "tiny": (0, 0.01),
            "small": (0.01, 0.05),
            "medium": (0.05, 0.15),
            "large": (0.15, 0.35),
            "huge": (0.35, 0.6),
            "enormous": (0.6, 1.0)
        }
        
        detected_size = "medium"
        for size, (min_val, max_val) in size_mapping.items():
            if min_val <= relative_size < max_val:
                detected_size = size
                break
        
        attributes['size'] = detected_size
        attributes['relative_size'] = float(relative_size)
        
        # Material
        material_texts = [t.format(material=m) for m in self.materials for t in self.material_templates[:1]]
        material_scores = self._score_texts(image_tensor, material_texts)
        material_idx = material_scores.argmax()
        attributes['material'] = self.materials[material_idx // len(self.material_templates[:1])]
        attributes['material_scores'] = {m: float(s) for m, s in zip(self.materials,
            material_scores.view(-1, len(self.material_templates[:1])).mean(dim=1))}
        
        return attributes
    
    def _score_texts(self, image_tensor: torch.Tensor, texts: List[str]) -> torch.Tensor:
        """Score image against text descriptions using CLIP."""
        with torch.no_grad():
            text_tokens = clip.tokenize(texts).to(self.device)
            image_features = self.clip_model.encode_image(image_tensor)
            text_features = self.clip_model.encode_text(text_tokens)
            
            # Normalize
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            # Compute similarity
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
                                extract_attributes: bool = True) -> List[Dict]:
        """
        Segment objects and extract their attributes.
        
        Args:
            image: Input image (H, W, 3) RGB or BGR
            extract_attributes: Whether to extract attributes (slower but more informative)
        
        Returns:
            List of dictionaries, each containing:
                - 'mask': Segmentation mask (H, W) bool
                - 'bbox': Bounding box [x1, y1, x2, y2]
                - 'class_id': Class ID
                - 'class_name': Class name
                - 'confidence': Detection confidence
                - 'attributes': Dictionary with color, size, material, etc.
                - 'description': Natural language description
        """
        # Convert to BGR if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Check if RGB (common) or BGR
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.dtype == np.uint8 else image
        else:
            image_bgr = image
        
        # Run YOLO segmentation
        results = self.yolo.predict(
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
        
        # Get class names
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
                try:
                    attributes = self.extract_attributes(image_rgb, mask, class_name)
                except Exception as e:
                    # Silently fail and use empty attributes
                    attributes = self._empty_attributes()
            else:
                attributes = self._empty_attributes()
            
            # Create description
            color = attributes.get('color', 'unknown')
            size = attributes.get('size', 'unknown')
            material = attributes.get('material', 'unknown')
            
            # Build description - only include non-unknown attributes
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
    
    def visualize(self,
                  image: np.ndarray,
                  objects: List[Dict],
                  show_attributes: bool = True) -> np.ndarray:
        """
        Visualize segmented objects with attributes.
        
        Args:
            image: Input image (H, W, 3) RGB
            objects: List of object dictionaries from segment_with_attributes
            show_attributes: Whether to show attribute text
        
        Returns:
            Visualization image
        """
        vis_image = image.copy()
        
        # Draw masks and bounding boxes
        for obj in objects:
            mask = obj['mask']
            bbox = obj['bbox']
            class_name = obj['class_name']
            confidence = obj['confidence']
            description = obj.get('description', class_name)
            
            # Draw mask
            color = np.random.randint(0, 255, 3).tolist()
            vis_image[mask] = vis_image[mask] * 0.6 + np.array(color) * 0.4
            
            # Draw bounding box
            x1, y1, x2, y2 = bbox
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # Draw text
            if show_attributes:
                text = f"{description} ({confidence:.2f})"
            else:
                text = f"{class_name} ({confidence:.2f})"
            
            # Put text with background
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


def create_attribute_segmentation(yolo_model: str = "yolov8m-seg",
                                   clip_model: str = "ViT-B/32",
                                   device: str = "cuda",
                                   conf_threshold: float = 0.25) -> AttributeSegmentation:
    """
    Create an AttributeSegmentation instance.
    
    Args:
        yolo_model: YOLO model name
        clip_model: CLIP model name
        device: Device to use
        conf_threshold: YOLO confidence threshold
    
    Returns:
        AttributeSegmentation instance
    """
    return AttributeSegmentation(
        yolo_model=yolo_model,
        clip_model=clip_model,
        device=device,
        conf_threshold=conf_threshold
    )

